"""Run a program's fit and transform on one suite the way a grade does: under the time, memory
and file limits, from outside the program, with every check on what it writes.

A grade names an account for the program's commands to run as. Each command then runs as that
account in a run folder that only that command can reach, and whatever it leaves behind is gone
before the next one starts: its processes, its files in the shared scratch folders, and (by
refusing the system calls that make them) anything it could keep in the kernel. So nothing a
command learns can reach a later command except through the files fit saves in its run folder.
Here, with no account named, the commands run as whoever started this file, under the same
limits and checks.
"""

from __future__ import annotations

import ast
import ctypes
import fnmatch
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from protocol import Prediction, load_prediction
from suites import Suite

# The time each command gets, in seconds of wall clock. The call that mixes the scoring rows
# among the matching rows is a larger batch and gets proportionally more than TRANSFORM_SECONDS.
BUILD_SECONDS = 180
FIT_SECONDS = 100
TRANSFORM_SECONDS = 20

MAX_FILES = 2_000
MAX_SUBMISSION_BYTES = 256 * 1024 * 1024
# How deep folders may be nested in the program's folder and in a run folder. The copies and
# removals of a folder go one call deeper for every level.
MAX_NESTING = 64
# What `submit` leaves out of the folder it sends (task.toml lists the same names). They are
# left out here too, so that a program measured where it was written is the program a grade gets.
NOT_SENT = (
    "__pycache__",
    ".pytest_cache",
    ".git",
    "target",
    "zig-cache",
    ".zig-cache",
    "zig-out",
    "scratch",
    "*.pyc",
    "*.o",
    "*.a",
    "*.so",
    "*.rlib",
)
MAX_ADDRESS_SPACE_BYTES = 8 * 1024**3
MAX_FILE_BYTES = 600 * 1024 * 1024
MAX_OPEN_FILES = 256
OUTPUT_TAIL_BYTES = 4_000
LOG_CHARACTERS = 4_000  # how much of a suite's commands' output a result keeps
CPU_THREAD_LIMIT = 4
# A scoring row transformed alone and the same row mixed among other rows may differ only by
# floating-point reduction-order noise. A transform that adapts to its batch moves its outputs
# far above this tolerance, which is relative to the scale of the data.
BATCH_CONTEXT_TOLERANCE = 1e-3
BANNED_PYTHON_MODULES = (
    "sklearn",
    "sae_lens",
    "dictionary_learning",
    "gamfit",
    "manifold_sae",
)
BANNED_NON_PYTHON_MARKERS = (*BANNED_PYTHON_MODULES, "sae-lens")
DEPENDENCY_FILES = {"package.json", "pyproject.toml", "requirements.txt"}
INTERPRETER_PATH = "/opt/venv/manifold-bench/bin:/usr/local/bin:/usr/bin:/bin"

# Where run folders and command logs are staged when a grade names an account: a folder of
# root's that the account cannot write, so it can neither leave anything there nor rename what
# the runner keeps there.
STAGING_FOLDER = Path("/var/lib/measure")
# Every folder the account can write outside its run folder. They are cleared of its files
# after each command.
SCRATCH_FOLDERS = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock")
# How long the account's processes get to be gone after they are killed, and the pause between
# two looks. A killed program with hundreds of working threads takes tens of seconds to be gone
# on a busy machine, and one that outlasts the wait is a fault of the machine, not of the program.
STOP_SECONDS = 60.0
STOP_PAUSE_SECONDS = 0.1
# How long the kill sent as the measured account is waited for before the grader sends its own.
SENDER_SECONDS = 2.0
# The system calls that keep data in the kernel after the process that made it has ended, by
# their x86-64 numbers: System V shared memory, semaphores and message queues, POSIX message
# queues, and kernel keys. A grading container cannot make a namespace of its own for them, so
# a filter refuses them.
KERNEL_STORE_CALLS = (29, 30, 31, 64, 65, 66, 67, 68, 69, 70, 71, 220, 240, 241, 242, 243, 244, 245, 248, 249, 250)

# A uid and a gid: the account a grade runs a program's commands as.
Account = tuple[int, int]


class SubmissionError(RuntimeError):
    """The program broke a rule or failed. The suite it was running on is invalid. `log` is the
    end of what its commands printed up to then."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


class HarnessFault(RuntimeError):
    """This machine cannot run a program the way a grade has to. Not the program's doing."""


# An invalid suite says why. A fit that ran out of time, a crash and a malformed output call
# for different fixes, so the fault is named, most specific first: a command that ran out of
# time also exits with an error, and calling that a crash would point at the wrong thing.
CONTRACT_FAULTS = (
    ("runtime_exceeded", ("exceeded",)),
    ("nondeterministic_transform", ("depends on unrelated rows", "inconsistent feature dictionary")),
    ("mutated_input", ("modified train.npz", "modified config.json", "modified eval.npz")),
    ("forbidden_dependency", ("forbidden end-to-end modeling dependency",)),
    ("unsafe_tree", ("symlink", "special file", "hard link", "exceeds file limits", "could not be copied")),
    ("packaging", ("must be a regular executable file", "must be a regular file", "must be a regular directory")),
    (
        "protocol",
        (
            "predictions.npz",
            "prediction arrays",
            "prediction magnitudes",
            "presence scores",
            "presence must",
            "learned feature count",
            "reconstruction must",
            "contributions must",
            "bias must",
        ),
    ),
    ("additive_identity_violated", ("additive error",)),
    ("permutation_equivariance_violated", ("permutation error",)),
    ("crashed", ("exited", "cannot execute")),
)


def classify_fault(message: str) -> str:
    """The name of the fault behind an invalid suite. Only the start of the message is read,
    up to its first colon: what follows can be a name the program chose."""
    head = message.split(": ", 1)[0].casefold()
    for name, markers in CONTRACT_FAULTS:
        if any(marker.casefold() in head for marker in markers):
            return name
    return "unclassified"


class PreparedSubmission:
    """A copy of the program's folder, built and checked, that every suite starts from."""

    def __init__(self, root: Path, build_seconds: float) -> None:
        self.root = root
        self.build_seconds = build_seconds

    def close(self) -> None:
        _remove_tree(self.root.parent)


class RunResult:
    """What a program wrote for one suite, how long its commands took (the four transforms in
    the order they ran: the matching rows, the scoring rows, the scoring rows permuted, and both
    mixed), how many files and bytes its run folder held after fit, and the end of what the
    commands printed."""

    def __init__(
        self,
        match: Prediction,
        score: Prediction,
        permuted: Prediction,
        permutation_inverse: np.ndarray,
        fit_seconds: float,
        transform_seconds: list[float],
        fit_left: tuple[int, int],
        log: str,
    ) -> None:
        self.match = match
        self.score = score
        self.permuted = permuted
        self.permutation_inverse = permutation_inverse
        self.fit_seconds = fit_seconds
        self.transform_seconds = transform_seconds
        self.fit_left = fit_left
        self.log = log


def _is_sent(name: str) -> bool:
    return not any(fnmatch.fnmatch(name, pattern) for pattern in NOT_SENT)


def _remove_tree(path: Path) -> None:
    """Remove a staging folder with whatever a program left in it. A tree nested deeper than
    Python's own removal can follow is left to rm, which follows any depth."""
    try:
        shutil.rmtree(path, ignore_errors=True)
    except RecursionError:
        subprocess.run(["rm", "-rf", "--", str(path)], capture_output=True, check=False)


def _copy_tree(source: Path, target: Path, symlinks: bool, ignore: Callable | None = None) -> None:
    """Copy a folder that has passed the checks. What still fails is the folder's doing: a path
    that fits where it was and not where it goes."""
    try:
        shutil.copytree(source, target, symlinks=symlinks, ignore=ignore)
    except (OSError, shutil.Error, RecursionError) as problem:
        raise SubmissionError("the folder could not be copied") from problem


def _lstat(path: Path, what: str) -> os.stat_result:
    """What an entry of a folder the program wrote is, without following a link. A path too
    long to name is the folder's fault."""
    try:
        return path.lstat()
    except OSError as problem:
        raise SubmissionError(f"{what} exceeds file limits: a path in it is too long to read") from problem


def _require_shallow(root: Path, folder: str, what: str) -> None:
    """Refuse a folder more than MAX_NESTING levels below root."""
    depth = len(Path(folder).relative_to(root).parts)
    if depth > MAX_NESTING:
        raise SubmissionError(f"{what} exceeds file limits: folders nested more than {MAX_NESTING} deep")


def _reject_outside_links(root: Path) -> None:
    """Refuse a folder with a file that is also linked from outside it. A folder arrives in a
    grade as an archive unpacked by root, and an archive can name any file of the machine as the
    target of a hard link: the file would then be copied into the run folder with the rest, and
    handed to the program. Two names for one file inside the folder are left alone, and so is
    what `submit` leaves out."""
    names_inside: dict[tuple[int, int], int] = {}
    link_counts: dict[tuple[int, int], tuple[int, Path]] = {}
    for parent, directories, files in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories if _is_sent(name)]
        for name in files:
            if not _is_sent(name):
                continue
            path = Path(parent) / name
            info = _lstat(path, "the program's folder")
            if not stat.S_ISREG(info.st_mode):
                continue
            key = (info.st_dev, info.st_ino)
            names_inside[key] = names_inside.get(key, 0) + 1
            link_counts[key] = (info.st_nlink, path)
    for key, (links, path) in link_counts.items():
        if links > names_inside[key]:
            raise SubmissionError(
                f"the program's folder contains a hard link to a file outside it: {path.relative_to(root)}"
            )


def _regular_tree(root: Path, sent_only: bool = False, what: str = "the program's folder") -> tuple[int, int]:
    """Refuse a folder that holds a link or a special file, folders nested too deep, or more
    files or bytes than the limits. With `sent_only`, what `submit` leaves out is not looked
    at. Returns the number of files and their bytes."""
    count = 0
    total = 0
    for parent, directories, files in os.walk(root, followlinks=False):
        if sent_only:
            directories[:] = [name for name in directories if _is_sent(name)]
            files = [name for name in files if _is_sent(name)]
        _require_shallow(root, parent, what)
        for name in (*directories, *files):
            path = Path(parent) / name
            info = _lstat(path, what)
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise SubmissionError(f"{what} contains a symlink or special file: {path.relative_to(root)}")
            if stat.S_ISREG(info.st_mode):
                count += 1
                total += info.st_size
    if count > MAX_FILES or total > MAX_SUBMISSION_BYTES:
        raise SubmissionError(f"{what} exceeds file limits: files={count}, bytes={total}")
    return count, total


def _constant_string(node: ast.AST) -> str | None:
    """The string a node spells when it is a literal or a sum of literals, so that
    ``__import__("sk" + "learn")`` is read like ``__import__("sklearn")``. Nothing is executed,
    and a sum of any length is read without going deeper for each term."""
    parts: list[str] = []
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Constant) and isinstance(current.value, str):
            parts.append(current.value)
        elif isinstance(current, ast.BinOp) and isinstance(current.op, ast.Add):
            pending.append(current.right)
            pending.append(current.left)
        else:
            return None
    return "".join(parts)


def _banned_module(name: str) -> str | None:
    module = name.casefold()
    for item in BANNED_PYTHON_MODULES:
        if module == item or module.startswith(f"{item}."):
            return item
    return None


def _forbidden_python_import(text: str) -> str | None:
    # A file that does not parse imports nothing. Besides a syntax error, a parse can run out
    # of depth or of memory on a long expression, and refuses some characters outright.
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            names = [parent, *(f"{parent}.{alias.name}" for alias in node.names)]
        else:
            names = []
        for name in names:
            marker = _banned_module(name)
            if marker is not None:
                return marker

        if not isinstance(node, ast.Call) or not node.args:
            continue
        function = node.func
        dynamic_import = isinstance(function, ast.Name) and function.id == "__import__"
        dynamic_import |= isinstance(function, ast.Attribute) and function.attr == "import_module"
        import_name = _constant_string(node.args[0]) if dynamic_import else None
        marker = _banned_module(import_name) if import_name is not None else None
        if marker is not None:
            return marker
    return None


def _forbidden_archive_member(names: list[str]) -> str | None:
    """A banned package named as a path component inside an archive. A wheel or zip keeps the
    package's name in its listing even when the file itself is renamed. Only names are read."""
    for name in names:
        for component in name.casefold().replace("-", "_").split("/"):
            for marker in BANNED_PYTHON_MODULES:
                normalized = marker.replace("-", "_")
                if component == normalized or component.startswith((f"{normalized}.", f"{normalized}-")):
                    return marker
    return None


def _scan_source(root: Path) -> None:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        # Archives are read before the size limit on text below, since a wheel is usually over it.
        if zipfile.is_zipfile(path):
            # An archive that cannot be opened names nothing: whatever opening it raises (a
            # damaged file, a zip version the reader does not know, a member's name that does
            # not decode) is skipped, and never a fault of the grader.
            try:
                with zipfile.ZipFile(path) as archive:
                    names = archive.namelist()
            except Exception:  # noqa: BLE001
                names = []
            marker = _forbidden_archive_member(names)
            if marker is not None:
                raise SubmissionError(f"forbidden end-to-end modeling dependency {marker!r} in {path.relative_to(root)}")
        if path.stat().st_size > 2_000_000:
            continue
        try:
            text = path.read_text(errors="strict").lower()
        except (UnicodeDecodeError, OSError):
            continue

        suffix = path.suffix.casefold()
        first_line = text.partition("\n")[0].casefold()
        is_python = suffix == ".py" or (not suffix and "python" in first_line)
        if is_python:
            marker = _forbidden_python_import(text)
        elif path.name.casefold() in DEPENDENCY_FILES:
            lowered = text.casefold()
            marker = next((item for item in BANNED_NON_PYTHON_MARKERS if item in lowered), None)
        else:
            marker = None
        if marker is not None:
            raise SubmissionError(f"forbidden end-to-end modeling dependency {marker!r} in {path.relative_to(root)}")


def _require_entrypoints(root: Path) -> None:
    for name in ("fit", "transform"):
        path = root / name
        if not path.is_file() or path.is_symlink() or not os.access(path, os.X_OK):
            raise SubmissionError(f"{name} must be a regular executable file")
    build = root / "build.sh"
    if build.exists() and (not build.is_file() or build.is_symlink()):
        raise SubmissionError("build.sh must be a regular file")


def _cpu_pinned(command: list[str]) -> list[str]:
    """The command held to the four cores the limits are stated for, on a machine with more.
    Affinity is inherited by every child, so a program gets four cores wherever it runs."""
    if sys.platform != "linux":
        return command
    taskset = shutil.which("taskset")
    available = os.cpu_count() or CPU_THREAD_LIMIT
    if taskset is None or available <= CPU_THREAD_LIMIT:
        return command
    return [taskset, "-c", f"0-{CPU_THREAD_LIMIT - 1}", *command]


def _resource_limits(timeout_seconds: int) -> None:
    def lower(kind: int, target: int) -> None:
        _, hard = resource.getrlimit(kind)
        limit = target if hard == resource.RLIM_INFINITY else min(target, hard)
        resource.setrlimit(kind, (limit, limit))

    # macOS rejects an address-space limit of this size from a child before exec.
    if sys.platform != "darwin":
        lower(resource.RLIMIT_AS, MAX_ADDRESS_SPACE_BYTES)
    # The time limit is wall clock on four cores, and RLIMIT_CPU counts CPU time over all
    # threads, so it is scaled to the four cores. It is only a second guard: the wall-clock
    # timer in _run_command is the deadline.
    lower(resource.RLIMIT_CPU, timeout_seconds * CPU_THREAD_LIMIT + 10)
    lower(resource.RLIMIT_FSIZE, MAX_FILE_BYTES)
    lower(resource.RLIMIT_NOFILE, MAX_OPEN_FILES)


def _deny_kernel_stores() -> None:
    """Refuse, for this process and everything it starts, the system calls in
    KERNEL_STORE_CALLS and every call made through another architecture's table (which would
    reach the same stores under other numbers)."""
    allow = 0x7FFF0000
    refuse = 0x00050000 | 1  # fail the call with EPERM
    x86_64 = 0xC000003E
    load_word, jump_if_equal, jump_if_at_least, give = 0x20, 0x15, 0x35, 0x06
    count = len(KERNEL_STORE_CALLS)

    def instruction(code: int, when_true: int, when_false: int, value: int) -> bytes:
        return struct.pack("HBBI", code, when_true, when_false, value)

    # Every jump lands on the last instruction, which refuses.
    program = [
        instruction(load_word, 0, 0, 4),
        instruction(jump_if_equal, 0, count + 3, x86_64),
        instruction(load_word, 0, 0, 0),
        instruction(jump_if_at_least, count + 1, 0, 0x40000000),
    ]
    for index, number in enumerate(KERNEL_STORE_CALLS):
        program.append(instruction(jump_if_equal, count - index, 0, number))
    program.append(instruction(give, 0, 0, allow))
    program.append(instruction(give, 0, 0, refuse))

    class FilterProgram(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.c_void_p)]

    body = b"".join(program)
    buffer = ctypes.create_string_buffer(body, len(body))
    filter_program = FilterProgram(len(program), ctypes.addressof(buffer))
    libc = ctypes.CDLL(None, use_errno=True)
    set_no_new_privileges, set_seccomp, filter_mode = 38, 22, 2
    if libc.prctl(set_no_new_privileges, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not set no_new_privs")
    if libc.prctl(set_seccomp, filter_mode, ctypes.byref(filter_program), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not install the system call filter")


def _before_command(timeout_seconds: int, account: Account | None) -> Callable[[], None]:
    """What a command's process does before it becomes the command."""

    def prepare() -> None:
        _resource_limits(timeout_seconds)
        if account is not None:
            _deny_kernel_stores()

    return prepare


def as_account(command: list[str], account: Account) -> list[str]:
    """The command run as the account, with no extra groups, no capabilities and no way to
    gain privileges."""
    setpriv = shutil.which("setpriv")
    if setpriv is None:
        raise HarnessFault("setpriv is missing, so a command cannot run as another account")
    return [
        setpriv,
        "--reuid",
        str(account[0]),
        "--regid",
        str(account[1]),
        "--clear-groups",
        "--inh-caps=-all",
        "--no-new-privs",
        *command,
    ]


def _thread_count(fields: dict[str, str]) -> int:
    """The number of threads a process's status gives, or 1 when it gives none."""
    try:
        return int(fields.get("Threads", "1").strip())
    except ValueError:
        return 1


def _account_processes(account: Account) -> list[int]:
    """The processes of the account that still run. A process is read by the ids in its status
    as well as by the uid of its /proc entry, which a process can turn into root's by making
    itself undumpable.

    A zombie has ended only when its status gives one thread. A process whose first thread has
    ended while another still runs is listed as a zombie too, with more than one thread, and
    that one is running. An ordinary program with several threads is listed that way for a
    moment whenever it ends, so seeing one is nothing against a program: it only means that
    there is still something to wait for.
    """
    numbers = [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    return [number for number in numbers if _runs_as_account(number, account)]


def _runs_as_account(number: int, account: Account) -> bool:
    """Whether the process with this number is the account's and still runs."""
    entry = Path("/proc") / str(number)
    try:
        entry_owner = entry.stat().st_uid
        status = (entry / "status").read_text()
    except OSError:
        return False
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    owners = {entry_owner, *(int(value) for value in fields.get("Uid", "").split())}
    is_zombie = fields.get("State", "").strip().startswith("Z")
    ended = is_zombie and _thread_count(fields) <= 1
    return account[0] in owners and not ended


def _send_kill(command: list[str]) -> bool:
    """Run the kill that is sent as the measured account, and say whether it went out. Its
    sender is a process of the account's while it sends, so a process the program left running
    can stop it before it has sent anything. It is waited for SENDER_SECONDS at most and then
    killed from here, which nothing of the account's can prevent, so a program cannot hold the
    grade at this wait."""
    environment = {"PATH": INTERPRETER_PATH}
    try:
        sender = subprocess.run(
            command,
            env=environment,
            capture_output=True,
            check=False,
            timeout=SENDER_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False
    return sender.returncode == 0


def _kill_listed(account: Account) -> None:
    """Kill, from here, each process a listing shows for the account. A number can pass to
    another process between the listing and the kill, so each one is looked at again just
    before its kill is sent."""
    for number in _account_processes(account):
        if not _runs_as_account(number, account):
            continue
        try:
            os.kill(number, signal.SIGKILL)
        except OSError:
            continue


def _end_processes(account: Account) -> None:
    """Kill every process the account still has, whatever session or group it moved to. The
    signal is sent as the account itself to every process it may signal, which is all of its
    own and nothing else, so no process can slip between a listing and a kill.

    The kill is sent before anything is looked at, whatever a listing would say, and again
    before every look. A killed program is not gone at once, so the looks go on for
    STOP_SECONDS, and only what outlasts them is a fault, of this machine and not of the
    program.

    When that kill did not go out (its sender was stopped, or there was nothing left for it to
    signal), each process a listing shows for the account is killed from here. That kill alone
    would go one process at a time, and a program that keeps starting others could stay ahead
    of it, which is why it is the second and not the only one.
    """
    kill_all = "import os, signal; os.kill(-1, signal.SIGKILL)"
    command = as_account([sys.executable, "-I", "-c", kill_all], account)
    deadline = time.monotonic() + STOP_SECONDS
    while True:
        if not _send_kill(command):
            _kill_listed(account)
        if not _account_processes(account):
            return
        if time.monotonic() > deadline:
            raise HarnessFault(f"the measured account's processes were not gone {STOP_SECONDS:.0f} s after they were killed")
        time.sleep(STOP_PAUSE_SECONDS)


def _clear_scratch(account: Account) -> None:
    """Remove the account's files from the shared scratch folders, and set the folders' own
    times back, which a command moves by making a file there."""
    for folder in SCRATCH_FOLDERS:
        if not os.path.isdir(folder):
            continue
        subprocess.run(
            ["find", folder, "-xdev", "-mindepth", "1", "-user", str(account[0]), "-delete"],
            capture_output=True,
            check=False,
        )
        os.utime(folder, ns=(0, 0))


def _reject_unsafe_entries(root: Path) -> None:
    """Refuse links, special files and folders nested too deep in a run folder before anything
    in it is read.

    The program owns this folder while its command runs, and every later step resolves names
    inside it: hashing the inputs, copying the folder for the next call, loading the
    predictions. A name replaced by a link to another path would turn each of those into a
    read or a write of that path, a FIFO would stall them, and a copy could not follow a tree
    nested without end.
    """
    for parent, directories, files in os.walk(root, followlinks=False):
        _require_shallow(root, parent, "the run folder")
        for name in (*directories, *files):
            path = Path(parent) / name
            info = _lstat(path, "the run folder")
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise SubmissionError(
                    f"run directory contains a symlink or special file after execution: {path.relative_to(root)}"
                )


def _chown_tree(root: Path, account: Account) -> None:
    os.chown(root, *account, follow_symlinks=False)
    for parent, directories, files in os.walk(root, followlinks=False):
        for name in (*directories, *files):
            os.chown(Path(parent) / name, *account, follow_symlinks=False)


def _staging(account: Account | None, prefix: str = "run-") -> Path:
    """A new folder to hold one run folder or one command's log. With an account it is root's
    and closed, and _run_command opens a run folder's only while a command runs inside it."""
    if account is None:
        return Path(tempfile.mkdtemp(prefix=f"measure-{prefix}"))
    if platform.machine() != "x86_64":
        raise HarnessFault("a program can be run as another account on x86-64 only")
    STAGING_FOLDER.mkdir(mode=0o711, parents=True, exist_ok=True)
    STAGING_FOLDER.chmod(0o711)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=STAGING_FOLDER))


def _run_command(
    command: list[str],
    cwd: Path,
    timeout_seconds: int,
    account: Account | None,
) -> tuple[float, str]:
    """Run one command of the program in its run folder and time it from outside. Returns the
    seconds it took and the end of what it printed."""
    temporary = cwd / "tmp"
    if temporary.is_symlink() or (temporary.exists() and not temporary.is_dir()):
        raise SubmissionError("tmp must be a regular directory, since a command's temporary files go there")
    temporary.mkdir(exist_ok=True)
    environment = {
        "PATH": INTERPRETER_PATH,
        "HOME": str(cwd),
        # The scratch folders are shared between commands, so a program's temporary files go
        # in its own run folder, which starts fresh for every call.
        "TMPDIR": str(temporary),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": str(CPU_THREAD_LIMIT),
        "OPENBLAS_NUM_THREADS": str(CPU_THREAD_LIMIT),
        "MKL_NUM_THREADS": str(CPU_THREAD_LIMIT),
        "NUMEXPR_NUM_THREADS": str(CPU_THREAD_LIMIT),
    }
    actual = command
    if account is not None:
        _chown_tree(cwd, account)
        actual = as_account(command, account)
        cwd.parent.chmod(0o711)
    actual = _cpu_pinned(actual)

    # The log is outside the run folder, in a folder the program cannot reach, and written
    # through a descriptor the command inherits, so the program cannot swap it for a link to
    # another file.
    log_folder = _staging(account, prefix="log-")
    log_path = log_folder / "command.log"
    timed_out = False
    try:
        started = time.monotonic()
        with log_path.open("ab") as log:
            try:
                process = subprocess.Popen(
                    actual,
                    cwd=cwd,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=_before_command(timeout_seconds, account),
                )
            except subprocess.SubprocessError as problem:
                raise HarnessFault(f"could not start {' '.join(command)} under the limits: {problem}") from problem
            except OSError as problem:
                raise SubmissionError(f"cannot execute {' '.join(command)}: {problem}") from problem
            try:
                code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
            elapsed = time.monotonic() - started

            # Stop whatever the command started, before anything it wrote is read.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            process.wait()
        tail = log_path.read_bytes()[-OUTPUT_TAIL_BYTES:].decode("utf8", errors="replace")
    finally:
        if account is not None:
            _end_processes(account)
            cwd.parent.chmod(0o700)
            _clear_scratch(account)
        _remove_tree(log_folder)

    _reject_unsafe_entries(cwd)
    if timed_out:
        raise SubmissionError(f"{' '.join(command)} exceeded {timeout_seconds}s", tail)
    if code != 0:
        raise SubmissionError(f"{' '.join(command)} exited {code}", tail)
    return elapsed, tail


def prepare_submission(solution: Path, account: Account | None = None) -> PreparedSubmission:
    """Copy what `submit` would send of the program's folder, check the copy, and run its
    build.sh in it when it has one. The copy is checked again after the build."""
    if not solution.is_dir() or solution.is_symlink():
        raise SubmissionError("the program's folder must be a regular directory")
    # Before anything is copied: a copy would follow a link and would wait on a special file.
    _regular_tree(solution, sent_only=True)
    _reject_outside_links(solution)

    parent = _staging(account)
    root = parent / "run"
    try:
        _copy_tree(solution, root, symlinks=True, ignore=shutil.ignore_patterns(*NOT_SENT))
        _regular_tree(root)
        _scan_source(root)
        _require_entrypoints(root)
        build_seconds = 0.0
        if (root / "build.sh").exists():
            build_seconds, _ = _run_command(["/bin/bash", "build.sh"], root, BUILD_SECONDS, account)
        _regular_tree(root)
        _scan_source(root)
        _require_entrypoints(root)
    except BaseException:
        _remove_tree(parent)
        raise
    return PreparedSubmission(root, build_seconds)


def _clear_name(path: Path) -> None:
    """Remove what a run folder holds under a name the runner or the program is about to write.
    A link is removed, not followed, and a folder under that name is the program's fault."""
    if path.is_dir() and not path.is_symlink():
        raise SubmissionError(f"{path.name} must be a regular file, and a folder of that name is in its place")
    if path.is_symlink() or path.exists():
        path.unlink()


def _write_fresh(path: Path, write: Callable[[Path], object]) -> None:
    """Write one of the grader's files into a run folder without following a link: a name
    already there is removed first, so a link parked at this path is not written through."""
    _clear_name(path)
    write(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise SubmissionError(f"{path.name} is not a regular file after writing")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_unchanged(path: Path, expected_hash: str, command: str) -> None:
    """A file the grader handed a command has to be there afterwards, a regular file with the
    bytes it had. A command that removed it, or left something else under its name, changed it."""
    if path.is_symlink() or not path.is_file() or _sha256(path) != expected_hash:
        raise SubmissionError(f"{command} modified {path.name}")


def _select_prediction(prediction: Prediction, rows: np.ndarray) -> Prediction:
    return Prediction(
        reconstruction=prediction.reconstruction[rows],
        presence=prediction.presence[rows],
        contributions=prediction.contributions[rows],
        bias=prediction.bias,
    )


def _prediction_discrepancy(left: Prediction, right: Prediction, x: np.ndarray) -> float:
    """The largest difference between two predictions of the same rows, relative to scale."""
    if left.n_features != right.n_features:
        return float("inf")
    scale = float(np.median(np.linalg.norm(x, axis=1))) + 1e-8
    return max(
        float(np.max(np.abs(left.reconstruction - right.reconstruction))) / scale,
        float(np.max(np.abs(left.contributions - right.contributions))) / scale,
        float(np.max(np.abs(left.presence - right.presence))) / (float(np.max(np.abs(left.presence))) + 1e-8),
        float(np.max(np.abs(left.bias - right.bias))) / scale,
    )


def run_suite(
    prepared: PreparedSubmission,
    suite: Suite,
    account: Account | None = None,
) -> RunResult:
    """Run fit on the suite's training rows and transform on its evaluation rows, and return
    what transform wrote. Raises SubmissionError when a command fails, runs out of time or
    breaks the contract."""
    max_features = int(suite.config["max_features"])
    config_text = json.dumps(suite.config, sort_keys=True) + "\n"
    logs: list[str] = []
    parent = _staging(account)
    root = parent / "run"
    try:
        _copy_tree(prepared.root, root, symlinks=False)
        _write_fresh(root / "train.npz", lambda path: np.savez(path, x=suite.train))
        _write_fresh(root / "config.json", lambda path: path.write_text(config_text))
        train_hash = _sha256(root / "train.npz")
        config_hash = _sha256(root / "config.json")

        fit_seconds, fit_log = _run_command(["./fit"], root, FIT_SECONDS, account)
        logs.append(f"fit:\n{fit_log}")
        _require_unchanged(root / "train.npz", train_hash, "fit")
        _require_unchanged(root / "config.json", config_hash, "fit")
        # The run folder as fit left it is copied for every transform call, outside any clock,
        # so it has the limits the sent folder has.
        fit_left = _regular_tree(root, what="what fit left in its run folder")

        def transform(rows: np.ndarray, timeout_seconds: int = TRANSFORM_SECONDS) -> tuple[Prediction, float]:
            # Every call starts from a new copy of what fit saved, so a transform cannot
            # remember the rows of one call and recognize them in the next.
            call_parent = _staging(account)
            call_root = call_parent / "run"
            try:
                _copy_tree(root, call_root, symlinks=False)
                _write_fresh(call_root / "eval.npz", lambda path: np.savez(path, x=rows))
                eval_hash = _sha256(call_root / "eval.npz")
                prediction_path = call_root / "predictions.npz"
                _clear_name(prediction_path)

                seconds, log = _run_command(["./transform"], call_root, timeout_seconds, account)
                logs.append(f"transform of {len(rows)} rows:\n{log}")
                _require_unchanged(call_root / "eval.npz", eval_hash, "transform")
                _require_unchanged(call_root / "config.json", config_hash, "transform")
                # The call reads nothing but the file the program wrote, so whatever it
                # raises is that file's fault: with the loader's own reason when it gave one,
                # and with a fixed one otherwise.
                try:
                    prediction = load_prediction(prediction_path, rows, max_features)
                except ValueError as problem:
                    raise SubmissionError(str(problem)) from problem
                except Exception as problem:  # noqa: BLE001
                    raise SubmissionError("predictions.npz cannot be read") from problem
                return prediction, seconds
            finally:
                _remove_tree(call_parent)

        # The matching and the scoring rows go in separate calls, so a transform cannot use one
        # set of rows while it writes its outputs for the other.
        match_prediction, match_seconds = transform(suite.match.x)
        score_prediction, score_seconds = transform(suite.score.x)
        same_bias = np.array_equal(match_prediction.bias, score_prediction.bias)
        if match_prediction.n_features != score_prediction.n_features or not same_bias:
            raise SubmissionError("transform emitted an inconsistent feature dictionary across calls")

        # Permuting the scoring rows must permute the outputs the same way and nothing else.
        inverse = np.argsort(suite.permutation)
        permuted, permuted_seconds = transform(suite.score.x[suite.permutation])

        # A scoring row's outputs must not depend on the other rows of its batch: the scoring
        # rows are transformed again at positions of the suite's own among the matching rows,
        # and have to come out as they did alone.
        cut = suite.match.x.shape[0]
        joined = np.concatenate([suite.match.x, suite.score.x], axis=0)
        mixed = joined[suite.mixing_order]
        score_positions = np.flatnonzero(suite.mixing_order >= cut)
        score_indices = suite.mixing_order[score_positions] - cut
        score_positions = score_positions[np.argsort(score_indices)]
        # The limit of a transform is stated for a batch of the scoring rows. This batch is
        # larger, so it is held to the same rows per second.
        mixed_limit = math.ceil(TRANSFORM_SECONDS * len(mixed) / max(len(suite.score.x), 1))
        mixed_prediction, mixed_seconds = transform(mixed, max(TRANSFORM_SECONDS, mixed_limit))
        mixed_scoring_rows = _select_prediction(mixed_prediction, score_positions)
        discrepancy = _prediction_discrepancy(score_prediction, mixed_scoring_rows, suite.score.x)
        if discrepancy > BATCH_CONTEXT_TOLERANCE:
            raise SubmissionError(
                "transform output for a row depends on unrelated rows in the same batch "
                f"(discrepancy {discrepancy:.3e} exceeds {BATCH_CONTEXT_TOLERANCE:.0e})"
            )

        return RunResult(
            match=match_prediction,
            score=score_prediction,
            permuted=permuted,
            permutation_inverse=inverse,
            fit_seconds=fit_seconds,
            transform_seconds=[match_seconds, score_seconds, permuted_seconds, mixed_seconds],
            fit_left=fit_left,
            log="\n".join(logs)[-LOG_CHARACTERS:],
        )
    except SubmissionError as problem:
        problem.log = "\n".join([*logs, problem.log])[-LOG_CHARACTERS:]
        raise
    finally:
        _remove_tree(parent)
