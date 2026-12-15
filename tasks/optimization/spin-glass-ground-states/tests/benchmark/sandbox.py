"""Run the solver's commands under an account of their own, with bounded resources, and leave
nothing of one command for the next.

A grade runs every command of the solver (its build and each call) as ACCOUNT, never as root.
Before and after each command every process of the account is killed, and everything it owns in
the folders every account may write is removed. Kernel-held stores (System V objects, POSIX
message queues, kernel keys) are refused by a system call filter, since a grading container cannot
clear them. A command's standard input, output and error are files of root's own, in a folder of
root's own, that the command gets as open descriptors, and its output is read the moment it exits.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time

Account = tuple[int, int]
ACCOUNT: Account = (1001, 1001)
INTERPRETER_PATH = "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
# The folders every account may write, made root's with mode 1777 at the start of a grade. Any
# other folder of the image that every account may write is found and added at the start too.
SCRATCH_FOLDERS = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock")
STAGING = Path("/var/lib/spin-glass-benchmark")
STOP_SECONDS = 60.0
STOP_PAUSE_SECONDS = 0.1
SENDER_SECONDS = 1.0
CLEAR_SECONDS = 120
OUT_OF_TIME = "the grade's time for the solver and the cleanup after it ran out"
# The memory the solver's processes may hold together, above what the container used before the
# grade ran any of them, and how often it is read. The container has 16 GiB, and one that goes over
# is killed whole, which would leave no grade at all. Modal's count runs ahead of what
# /proc/meminfo shows while memory grows fast, so the limit leaves most of the container free.
MEMORY_BYTES = 4 * 1024**3
MEMORY_POLL_SECONDS = 0.01
_memory_at_start = [0]
# When the grade's own budget for the solver's commands and their cleanup ends (time.monotonic),
# or None for a preview.
_deadline: list[float | None] = [None]


def set_deadline(seconds: float) -> None:
    """Give everything that follows, the solver's commands and the removal of what they leave,
    `seconds` in all."""
    _deadline[0] = time.monotonic() + seconds


def time_left() -> float:
    return float("inf") if _deadline[0] is None else _deadline[0] - time.monotonic()
KERNEL_STORE_CALLS = (29, 30, 31, 64, 65, 66, 67, 68, 69, 70, 71, 220, 240, 241, 242, 243, 244, 245, 248, 249, 250)
_open_folders: list[str] = list(SCRATCH_FOLDERS)


class SubmissionError(RuntimeError):
    """The solver failed a check or exceeded a limit."""


class HarnessFault(RuntimeError):
    """The grade cannot be trusted and must be retried."""


class Limits:
    """What one command may use. Each process gets the address space, the size of any one file
    and the number of open descriptors, and the account gets the number of its processes and
    threads together."""

    def __init__(self, address_bytes: int, file_bytes: int, processes: int, descriptors: int = 256):
        self.address_bytes = address_bytes
        self.file_bytes = file_bytes
        self.processes = processes
        self.descriptors = descriptors


def initialize() -> None:
    """Make the shared folders root's with mode 1777, find every other folder that any account may
    write, close world-writable files to other accounts, and make the staging folder."""
    if os.geteuid() != 0 or platform.machine() != "x86_64":
        raise HarnessFault("official grading requires x86-64 Linux and root")
    for name in SCRATCH_FOLDERS:
        folder = Path(name)
        folder.mkdir(parents=True, exist_ok=True)
        os.chown(folder, 0, 0)
        folder.chmod(0o1777)
        if stat.S_IMODE(folder.stat().st_mode) != 0o1777:
            raise HarnessFault("cannot protect shared scratch: " + name)
    found = subprocess.run(
        ["find", "/", "(", "-path", "/proc", "-o", "-path", "/sys", ")", "-prune", "-o",
         "-perm", "-0002", "(", "-type", "d", "-o", "-type", "f", ")", "-printf", "%y %p\\0"],
        capture_output=True, timeout=300,
    )
    for item in found.stdout.split(b"\0"):
        if not item:
            continue
        kind, path = item.decode(errors="surrogateescape").split(" ", 1)
        if kind == "f":
            os.chown(path, 0, 0, follow_symlinks=False)
            os.chmod(path, 0o600)
        elif path not in _open_folders and not path.startswith("/dev/pts"):
            _open_folders.append(path)
    _memory_at_start[0] = memory_in_use()
    # Root's home is open to listing in a Modal container whatever the image says.
    os.chmod("/root", 0o700)
    STAGING.mkdir(parents=True, exist_ok=True)
    os.chown(STAGING, 0, 0)
    STAGING.chmod(0o711)
    clean()


def memory_in_use() -> int:
    """The container's memory in use, in bytes: MemTotal less MemAvailable. It counts every
    process, a detached one or one whose first thread has ended included, and /dev/shm."""
    values = {}
    with open("/proc/meminfo") as stream:
        for line in stream:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                values[name] = int(rest.split()[0]) * 1024
    return values["MemTotal"] - values["MemAvailable"]


def open_folders() -> list[str]:
    return list(_open_folders)


def _clear(command: list[str]) -> subprocess.CompletedProcess:
    """Run a command that removes or looks for what the solver left. One that cannot finish in
    CLEAR_SECONDS faces more than any solver needs to leave, which is the solver's fault."""
    left = time_left()
    if left <= 0:
        raise SubmissionError(OUT_OF_TIME)
    try:
        return subprocess.run(command, capture_output=True, timeout=min(CLEAR_SECONDS, left))
    except subprocess.TimeoutExpired:
        if time_left() <= 0:
            raise SubmissionError(OUT_OF_TIME) from None
        raise SubmissionError("the solver left more files than could be removed in %d seconds"
                              % CLEAR_SECONDS) from None


def clean(account: Account | None = ACCOUNT) -> None:
    """End every process of the account and remove what it owns in the folders it may write."""
    if account is None:
        return
    _end_processes(account)
    for folder in _open_folders:
        if not os.path.isdir(folder):
            continue
        _clear(["find", folder, "-xdev", "-mindepth", "1", "-user", str(account[0]), "-delete"])
        left = _clear(["find", folder, "-xdev", "-mindepth", "1", "-user", str(account[0]), "-print", "-quit"])
        if left.returncode:
            raise HarnessFault("cannot search shared folder: " + folder)
        if left.stdout:
            raise SubmissionError("the solver left files in %s that could not be removed" % folder)
        if folder in SCRATCH_FOLDERS:
            os.utime(folder, ns=(0, 0))


def staging(account: Account | None, prefix: str = "run-") -> tempfile.TemporaryDirectory:
    """A new folder of root's own under the root-owned staging parent (or anywhere, for a
    preview), for files the solver never writes."""
    return tempfile.TemporaryDirectory(prefix=prefix, dir=STAGING if account is not None else None)


@contextlib.contextmanager
def work_folder(account: Account | None, prefix: str = "work-"):
    """A new folder under the staging parent for the solver to write in, removed afterwards with
    rm, which goes as deep as the solver made it."""
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=STAGING if account is not None else None))
    try:
        yield path
    finally:
        if os.geteuid() != 0:
            # A preview's built folder is read-only to its own owner, who must open it again first.
            _clear(["chmod", "-R", "u+rwX", "--", str(path)])
        _clear(["rm", "-rf", "--one-file-system", "--", str(path)])
        if os.path.lexists(path):
            raise SubmissionError("a folder the solver wrote in could not be removed")


def _prepare(account: Account | None, limits: Limits, seconds: float):
    cpu_seconds = int(seconds * 8) + 10

    def prepare():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (limits.address_bytes, limits.address_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.file_bytes, limits.file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (limits.descriptors, limits.descriptors))
        if account is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (limits.processes, limits.processes))
            _deny_kernel_stores()
    return prepare


class Outcome:
    """What a command did: its exit status, what it wrote, and its wall-clock seconds, or that it
    was still running at its limit, or that its standard output went over its limit."""

    def __init__(self, returncode: int | None, stdout: bytes, stderr: bytes, seconds: float,
                 expired: bool, too_long: bool, over_memory: bool):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.seconds = seconds
        self.expired = expired
        self.too_long = too_long
        self.over_memory = over_memory


def run(argv: list[str], cwd: Path, account: Account | None, stdin: bytes, seconds: float,
        limits: Limits, max_output: int, extra_path: str = "") -> Outcome:
    """Run one command and time it from outside, from its start to its exit, with nothing of the
    cleanup or the checks inside the time.

    Limits and the filter are installed while the child is root. setpriv drops its identity at
    exec, so another process of that identity cannot stop the child before its exec and leave
    Popen waiting without a deadline. The command's output is read the moment it exits: anything a
    process it left running writes later is never read.
    """
    clean(account)
    actual = [str(arg) for arg in argv]
    if account is not None:
        actual = as_account(actual, account)
    path = INTERPRETER_PATH if not extra_path else extra_path + ":" + INTERPRETER_PATH
    env = dict(PATH=path, LANG="C.UTF-8", HOME=str(cwd), TMPDIR=str(cwd), TMP=str(cwd),
               TEMP=str(cwd), PYTHONDONTWRITEBYTECODE="1")
    with staging(account, "log-") as logdir:
        # Each command has new root-only files, so its inherited descriptors reach only its own
        # input and output.
        with (Path(logdir) / "input").open("w+b") as stdin_file, \
             (Path(logdir) / "stdout").open("w+b") as stdout_file, \
             (Path(logdir) / "stderr").open("w+b") as stderr_file:
            stdin_file.write(stdin)
            stdin_file.seek(0)
            expired, over_memory, ended = threading.Event(), threading.Event(), threading.Event()
            start = time.perf_counter()
            try:
                proc = subprocess.Popen(actual, cwd=cwd, env=env, stdin=stdin_file,
                                        stdout=stdout_file, stderr=stderr_file,
                                        start_new_session=True,
                                        preexec_fn=_prepare(account, limits, seconds))
            except (OSError, subprocess.SubprocessError) as exc:
                raise HarnessFault("could not start the measured process") from exc

            def kill():
                expired.set()
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            # The limit counts from just before the process was started.
            watchdog = threading.Timer(max(0.0, seconds - (time.perf_counter() - start)), kill)
            watchdog.start()

            def watch_memory():
                # Read the memory often and kill from root at once, since memory can grow by
                # gigabytes in a tenth of a second and the container must never reach its limit.
                limit = _memory_at_start[0] + MEMORY_BYTES
                while not ended.wait(MEMORY_POLL_SECONDS):
                    if memory_in_use() > limit:
                        over_memory.set()
                        while not ended.is_set():
                            if proc.returncode is None:
                                try:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                            _kill_listed(account, spare_senders=True)
                            time.sleep(0.001)

            memory_watch = threading.Thread(target=watch_memory, daemon=True)
            if account is not None:
                memory_watch.start()
            out = err = b""
            try:
                proc.wait()
                elapsed = time.perf_counter() - start
                out = os.pread(stdout_file.fileno(), max_output + 1, 0)
                err_size = os.fstat(stderr_file.fileno()).st_size
                err = os.pread(stderr_file.fileno(), max_output, max(0, err_size - max_output))
            finally:
                watchdog.cancel()
                watchdog.join()
                try:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    clean(account)
                finally:
                    # The memory is watched until every process the command left is gone.
                    ended.set()
                    if memory_watch.is_alive():
                        memory_watch.join()
    return Outcome(proc.returncode, out[:max_output], err[-max_output:], elapsed, expired.is_set(),
                   len(out) > max_output, over_memory.is_set())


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


def as_account(command: list[str], account: Account) -> list[str]:
    """The command run as the account, with no extra groups, no capabilities and no way to
    gain privileges."""
    setpriv = shutil.which("setpriv")
    if setpriv is None:
        raise HarnessFault("setpriv is missing, so a command cannot run as another account")
    return [setpriv, "--reuid", str(account[0]), "--regid", str(account[1]), "--clear-groups",
            "--inh-caps=-all", "--no-new-privs", *command]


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
    sender is a process of the account's while it sends, so a process the solver left running
    can stop it before it has sent anything. It is waited for SENDER_SECONDS at most and then
    killed from here, which nothing of the account's can prevent, so a solver cannot hold the
    grade at this wait."""
    try:
        sender = subprocess.run(command, env={"PATH": INTERPRETER_PATH}, capture_output=True,
                                check=False, timeout=SENDER_SECONDS)
    except subprocess.TimeoutExpired:
        return False
    return sender.returncode == 0


def _parent(number: int) -> int:
    try:
        status = (Path("/proc") / str(number) / "status").read_text()
    except OSError:
        return 0
    for line in status.splitlines():
        if line.startswith("PPid:"):
            return int(line.split()[1])
    return 0


def _kill_listed(account: Account, spare_senders: bool = False) -> None:
    """Kill, from here, each process a listing shows for the account. A number can pass to
    another process between the listing and the kill, so each one is looked at again just
    before its kill is sent. With spare_senders, a process that this grader started itself (the
    cleanup's kill sender) is left to send its kill."""
    for number in _account_processes(account):
        if not _runs_as_account(number, account):
            continue
        if spare_senders and _parent(number) == os.getpid():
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
    before every look. A killed process is not gone at once, so the looks go on for
    STOP_SECONDS, and only what outlasts them is a fault, of this machine and not of the
    solver.

    When that kill did not go out (its sender was stopped, or there was nothing left for it to
    signal), each process a listing shows for the account is killed from here. That kill alone
    would go one process at a time, and a solver that keeps starting others could stay ahead
    of it, which is why it is the second and not the only one.
    """
    kill_all = "import os, signal; os.kill(-1, signal.SIGKILL)"
    command = as_account([sys.executable, "-I", "-c", kill_all], account)
    deadline = time.monotonic() + STOP_SECONDS
    while True:
        # Root's kill goes out after every sender, whatever the sender reported, in case a
        # process of the account kept the sender's kill from reaching it.
        _send_kill(command)
        _kill_listed(account)
        if not _account_processes(account):
            return
        if time.monotonic() > deadline:
            raise HarnessFault("the solver's processes were not gone %.0f s after they were killed"
                               % STOP_SECONDS)
        time.sleep(STOP_PAUSE_SECONDS)
