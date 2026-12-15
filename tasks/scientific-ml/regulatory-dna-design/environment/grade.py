#!/opt/venv/bin/python
"""Grade the varseq tree in /app/solution: run its design() as an unprivileged user, on starting
sequences it meets for the first time in this grade, and score what it returned on the held-out
models.

    /opt/venv/bin/python /tests/grade.py [--solution /app/solution] [--out /logs/verifier]

This is the trusted half of a grade. It holds the held-out models (held_out/, readable by root
only) and never imports the submission's code. For every call of design() it starts two processes:
the oracle service, which holds the activity model and counts the sequences it scores, and
run_design.py, the untrusted half, as the user `nobody`. Then it reads back the designed sequences
and scores those strings here.

The graded call is made score.GRADED_CALLS times, each on its own eight starting sequences, with
its own query budget, its own oracle service and its own wall clock. One call is noisy: a design's
held-out z varies by a couple of z between starting sequences, and four calls are what makes the
two numbers of a grade separate close submissions.

Between one step of a grade and the next, four things of the step's are cleared: its processes, the
files it left, what it could have kept in the kernel, and the access times of the tree copy. A step
gets a folder of its own, which is its HOME, its TMPDIR and the folder it runs in, under a folder
only root can write. When the step is over, every process of its account is killed, by a signal
sent as the account to everything it may signal, and by root to each one a listing shows when the
sender of that signal was stopped, and the grade does not go on while one is left.
Then its result is read, then its folder goes, and then everything its account owns at any depth
under the folders it could otherwise write (SCRATCH_FOLDERS) is removed and those folders' own
times are set back. Then every file and folder of the tree copy, which every step reads, gets its
access time set back, since a read or a listing moves it and the next step could look. The scratch
folders are given the sticky bit before the first step, which a container may start without, so
the account cannot rename what is not its own in them, and every file of someone else's that the
account could write into is closed to it, since what it wrote there would outlast the sweep. The
folder the submission arrived in is sealed to root before any step runs, because a snapshot
carries a uid and a mode for every file in it. And a step's process runs under a filter that
refuses the system calls that keep data in the kernel after their maker has ended
(KERNEL_STORE_CALLS), so there is nothing of that kind to remove. Otherwise a replay or an
invalid-argument call, each of which has a real query budget, could spend it on sequences of its
choosing, write down what it learned and read it back in a graded call, past the budget a
condition counts.

What the score rests on from the untrusted half is exactly one thing: the returned strings. Every
other fact the score depends on is measured here or in the oracle service:

    the starting sequences    drawn here, out of held_out/, and handed to the call
    the queries spent         counted by the oracle service and asked of it
    the held-out activity     held_out_models.held_out_z on the strings
    the output contract       score.contract_error on the strings
    the determinism replays   two runs of design(), compared here

Two conditions rest on what a step reports of itself, because only the process that runs the
submission's code can say: that varseq and design() resolve inside the submitted tree, and which
of the invalid-argument calls raised ValueError. A submission could make its step report either
falsely. Neither is the score, and a grade takes from them a yes or a no and nothing more: the
reasons it prints for them are its own.

The score is the held-out activity of the designs and nothing else: the mean over designs of the
minimum over the held-out models of a design's z-score on the graded track. The shown number comes
from score.PUBLIC_DESIGNS designs of every graded call, drawn here and named nowhere the submission
or the agent can read, and the number that decides a run from the designs that are left, so the two
never share a design and a submission cannot tell which of its designs is which. Everything else a
grade checks is a condition the grade is valid under, and every condition holds of every graded
call: a submission either earns a score or has none.

Writes reward.json (valid, and public and private when the grade is valid), report.txt (what the
agent is shown) and report.json (everything). There are three kinds of outcome:

- Every condition holds: valid = 1, with the two numbers.
- A condition does not hold (the tree cannot be graded or is too deep to copy, a graded call
  raises, overruns its wall clock or breaks the output contract, the replays disagree, an
  invalid-argument call does not raise ValueError, a step leaves more behind than can be
  cleared): valid = 0, no score, and the reason in report.txt.
- The grade itself could not run (the held-out models unreadable, the oracle service will not
  start, not root, a process of a step that will not die, a folder of someone else's that cannot
  be looked into, the copy of the tree failing for any reason but its depth): this raises before
  reward.json is written, so the grade is recorded as failed and the submission can be sent
  again.

report.txt carries no text the submission wrote. A message from inside design(), or the length of
something it returned, would be a way to carry this grade's starting sequences back to the machine
the agent works on, so a failure is shown in the grader's own words, with the submission's
exception kept in report.json for the maintainers. The only numbers in it that a submission chooses
are the counts the agent needs to pace itself: the queries each graded call spent, how long each
one ran, the fewest and the most substitutions its designs used, which of the eight
invalid-argument calls its step reported as raising ValueError, and the exit code of a step that
wrote no result.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import pwd
import random
import secrets
import select
import shutil
import signal
import site
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import IO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracle_client as client  # noqa: E402
import score as S  # noqa: E402

HELD_OUT = HERE / "held_out"
HELD_OUT_FILES = ("evaluatorA.pt", "evaluatorB.pt", "evaluatorC.pt", "znorm_stats.json",
                  "natural_peaks.npy")
MAX_HANDOFF_BYTES = 4 * 1024 * 1024
SERVICE_START_S = 180
SERVICE_ASK_S = 60
# The account a step runs as, and every folder it can write outside the folder it is given.
# Everything it owns under them, at any depth, is removed before the next step, so that nothing it
# learned in a step with a query budget of its own reaches a graded call. In this image the account
# can reach and write /tmp, /var/tmp and /dev/shm and nothing else, which check_image.py asserts at
# build time. /run/lock is here because an image that gained it would be swept as well.
STEP_USER = "nobody"
SCRATCH_FOLDERS = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock")
# Where the grade keeps its own folders: the copy of the tree, each step's folder, the oracle's
# socket. Root's alone to write and closed to listing, so the account can reach what it is told the
# path of and can neither leave anything beside it nor rename it. Not under /tmp, where a container
# without the sticky bit would let the account move a folder of root's from under the grade.
STAGING_FOLDER = Path("/var/lib/regulatory-dna-design")
# The most files a grade closes to the step's account before its first step. A container that
# starts with more than this open to it is not one to grade in, and the grade raises.
MAX_FILES_CLOSED = 2000
# The longest the clearing after one step may take, counted from the moment the step's own process
# ended or ran out its clock: stopping everything its account still runs, then removing what it
# left. A process with many threads takes a while to be gone after the kill, so the stopping waits
# for as long as this allows, and the grade raises if something still runs then. A step that leaves
# more files than can be removed in what is left of the time makes the grade invalid, so a grade
# cannot be kept busy clearing up.
SWEEP_TIMEOUT_S = 60
# How long the grade waits for its own process that sends the kill as the step's account, before
# root kills that process and sends the kill itself. The sender needs a few hundredths of a second
# when nothing holds it.
SIGNAL_WAIT_S = 1.0
# How much of what a step wrote to its error stream is kept: the end of it. The rest is read and
# dropped as it comes, so a step that writes without end fills neither a pipe nor this process.
ERROR_STREAM_KEPT_BYTES = 8192
# How often a grade looks whether a step that writes nothing has ended.
ERROR_STREAM_POLL_S = 0.02
# Why a step produced nothing to judge, in the grader's own words. The submission's own message is
# not shown, so nothing it writes can carry a starting sequence back to the agent's machine. They
# are kept apart by who can say them: a step's own result can name one of STEP_FAILURES, and only
# this file finds one of GRADE_FAILURES, so no step can have a report say that it was not run.
STEP_FAILURES = {
    "budget": "the call went past its query budget",
    "raised": "design() raised an exception",
    "contract": "design() returned something that is not a list of sequences",
    "step-crash": "the step crashed before design() returned",
}
GRADE_FAILURES = {
    "timeout": "the call did not finish inside its wall clock",
    "no-output": "the step wrote no result",
    "unparseable": "the step's result could not be read",
    "oversize": "the step's result was too large",
    "left-behind": "the step left more behind than a grade clears between steps",
    "not-run": "the step was not run, because an earlier step left more behind than a grade clears",
}
LEFT_BEHIND = ("a step left more behind than a grade clears between steps in "
               f"{SWEEP_TIMEOUT_S} s, or left it where it cannot be removed")
# What a grade keeps of a step's own account of itself, and how much of each. The file is written
# by a process that runs the submission's code, so nothing in it is kept whole.
STEP_SAYS = {"reason": 60, "exception": 80, "detail": 600}


# The system calls that keep data in the kernel after the process that made it has ended, by their
# x86-64 numbers: System V shared memory, semaphores and message queues, POSIX message queues, and
# kernel keys. None of them is a file, so the sweep between steps cannot see what they hold.
# Measured in this container without the filter: the step's account makes a System V segment, a
# semaphore set and a message queue, with a key or with IPC_PRIVATE, and another process of the
# account finds each of them afterwards with what was written in it, by its key or just by trying
# small identifiers, and it makes a POSIX message queue, which is found again by its name. A kernel
# key is refused to the account here as it is, and is in the list because it is the same kind of
# store wherever it is allowed. The container does not let a step have a namespace of its own for
# any of them (unshare is refused even to root), and root cannot remove the account's semaphore
# set or queue (EPERM), so they cannot be cleared afterwards. So a filter refuses the calls
# outright, for a step's process and everything it starts: with it each of those calls fails with
# EPERM, and numpy and torch, which use none of them, run as before.
KERNEL_STORE_CALLS = (29, 30, 31, 64, 65, 66, 67, 68, 69, 70, 71, 220, 240, 241, 242, 243, 244, 245,
                      248, 249, 250)
# What a stand-in for a step tries under the filter before a grade trusts it, as raw system calls
# so that nothing stands between the attempt and the kernel. It makes one object of each of the
# four kinds an account can make here, then makes every call in the list with empty arguments, by
# its own number and by its number in the x32 table, and says which of all that was not refused
# with EPERM. Then it imports what a design() needs. The 32-bit table cannot be called from Python,
# so the stand-in does not try it: the filter refuses every call that does not come through the
# x86-64 table, whatever its number, before it looks at the number at all.
FILTER_STAND_IN = r"""
import ctypes, json, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
refused_calls = json.loads(sys.argv[1])
private, create, read_write, x32, not_permitted = 0, 0o1000 | 0o600, 0o102, 0x40000000, 1
attempts = {
    "a System V shared memory segment": (29, private, 4096, create),
    "a System V semaphore set": (64, private, 1, create),
    "a System V message queue": (68, private, create),
    "a POSIX message queue": (240, ctypes.c_char_p(b"regulatory-dna-design-probe"), read_write,
                              0o600, None),
}
def raw(arguments):
    # Every whole number as a full machine word, which is what a raw system call reads.
    ctypes.set_errno(0)
    answer = libc.syscall(*[ctypes.c_long(value) if isinstance(value, int) else value
                            for value in arguments])
    return answer, ctypes.get_errno()
made = [name for name, arguments in attempts.items() if raw(arguments)[0] >= 0]
allowed = [number for number in refused_calls for table in (0, x32)
           if raw((table + number, 0, 0, 0, 0, 0)) != (-1, not_permitted)]
import numpy, torch
print(json.dumps({"made": made, "allowed": allowed, "imports": [numpy.__name__, torch.__name__]}))
"""


def deny_kernel_stores() -> None:
    """Refuse, for this process and everything it starts, the system calls in KERNEL_STORE_CALLS
    and every call made through another architecture's table, which would reach the same stores
    under other numbers."""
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


class GraderFault(Exception):
    """The grade could not run. Raised, never scored: a fault of the grading machine looks the same
    as a submission that cheats as hard as it can, so it must never be recorded as a low score."""


class OutOfTime(Exception):
    """A clearing went past its time limit."""


class Finding(dict):
    """What this file found about a step that gave no result of its own to judge, with one of
    GRADE_FAILURES as its reason. A step's own result is read into a plain dict, so nothing a step
    writes is ever one of these."""


class ErrorStreamTail:
    """The end of what a step wrote to its error stream. The stream is a pipe: left unread it would
    stop the step when it filled, and read whole into this process it would take as much memory as
    the step chose to write. So it is read as it comes, here and not in a thread of its own, since
    this process forks, and all but the end of it is dropped."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.stream = stream
        self.kept = b""
        self.ended = False
        os.set_blocking(stream.fileno(), False)

    def read_some(self, wait: float) -> bool:
        """Read what is in the pipe, waiting up to `wait` seconds for it. False when there was
        nothing: the wait passed, or the stream had ended already, which every process that held
        it can bring about by closing it and running on."""
        if self.ended:
            time.sleep(wait)
            return False
        ready, _, _ = select.select([self.stream], [], [], wait)
        if not ready:
            return False

        try:
            chunk = os.read(self.stream.fileno(), 65536)
        except BlockingIOError:
            return False
        if not chunk:
            self.ended = True
        self.kept = (self.kept + chunk)[-ERROR_STREAM_KEPT_BYTES:]
        return True

    def follow(self, process: subprocess.Popen, until: float) -> bool:
        """Read the stream for as long as the step's process runs. False when it still ran at
        `until`, which is the end of its wall clock."""
        while process.poll() is None:
            left = until - time.monotonic()
            if left <= 0:
                return False
            self.read_some(min(left, ERROR_STREAM_POLL_S))
        return True

    def text(self) -> str:
        """The end of the stream as text, asked for once every process that could write to it is
        gone: what is still in the pipe is read, and the pipe is closed."""
        while self.read_some(0.0):
            pass
        self.stream.close()
        return self.kept.decode(errors="replace")


def entries_under(root: Path, skip_git: bool = False) -> Iterator[os.DirEntry]:
    """Every entry under a folder, a folder before what it holds, without recursion: a tree can be
    nested deeper than the interpreter recurses. A link is given and never followed, and a real
    folder named .git is neither given nor entered when asked, since it is not part of a
    submission."""
    pending = [str(root)]
    while pending:
        with os.scandir(pending.pop()) as listing:
            for entry in listing:
                real_folder = entry.is_dir(follow_symlinks=False)
                if skip_git and entry.name == ".git" and real_folder:
                    continue
                yield entry
                if real_folder:
                    pending.append(entry.path)


def unusable(solution: Path) -> list[str]:
    """Why the tree cannot be graded (empty when it can): a symbolic link anywhere in it, too many
    files and folders, too many bytes, a required file missing, or a tree that cannot be read to
    the end. The walk stops at the limit on entries, so no tree makes it long."""
    if solution.is_symlink() or not solution.is_dir():
        return [f"there is no folder {solution}"]
    errors: list[str] = []
    entry_count = 0
    file_count = 0
    byte_count = 0
    try:
        for entry in entries_under(solution, skip_git=True):
            entry_count += 1
            if entry_count > S.MAX_FILES:
                break
            if entry.is_symlink():
                # A name is bytes of the submission's choosing and need not be text.
                name = os.fsencode(os.path.relpath(entry.path, solution)).decode(errors="replace")
                errors.append(f"links are not allowed: {name}")
            elif entry.is_file(follow_symlinks=False):
                file_count += 1
                byte_count += entry.stat(follow_symlinks=False).st_size
    except OSError as problem:
        return [f"the tree cannot be read to the end ({problem.strerror})"]

    if file_count == 0:
        return [f"{solution} is empty"]
    if entry_count > S.MAX_FILES:
        errors.append(f"more than {S.MAX_FILES} files and folders")
    if byte_count > S.MAX_BYTES:
        errors.append(f"{byte_count} bytes, over the {S.MAX_BYTES} limit")
    for required in S.REQUIRED_FILES:
        if not (solution / required).is_file():
            errors.append(f"the tree does not contain {required}")
    return errors


def copy_tree(solution: Path, tree: Path) -> None:
    """A root-owned copy of the tree's folders and regular files for design() to run from:
    readable by the unprivileged user and writable by nobody, so one run of design() cannot change
    what the next one imports."""
    tree.mkdir(parents=True, exist_ok=True)
    tree.chmod(0o755)
    for entry in entries_under(solution, skip_git=True):
        target = tree / Path(entry.path).relative_to(solution)
        if entry.is_symlink():
            continue
        if entry.is_dir(follow_symlinks=False):
            target.mkdir(exist_ok=True)
            target.chmod(0o755)
        elif entry.is_file(follow_symlinks=False):
            shutil.copyfile(entry.path, target, follow_symlinks=False)
            target.chmod(0o644)


def seal(solution: Path) -> None:
    """Make the folder the submission arrived in root's alone, once its copy has been taken.

    A snapshot carries a uid and a mode for every file in it and can be built by hand, so this
    folder can arrive belonging to the account that runs design() or open to it. Nothing reads it
    after the copy, so it is the account's one place to leave something behind that the sweep
    between steps does not cover. Closing the folder itself closes all of it, whatever the entries
    inside belong to: no path leads to them but through it, and a submission holds no hard links.
    """
    os.chown(solution, 0, 0)
    solution.chmod(0o700)


def staging(prefix: str) -> Path:
    """A new folder of the grade's own under STAGING_FOLDER, which the step's account can pass
    through and can neither list nor write."""
    STAGING_FOLDER.mkdir(mode=0o711, parents=True, exist_ok=True)
    os.chown(STAGING_FOLDER, 0, 0)
    STAGING_FOLDER.chmod(0o711)
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=STAGING_FOLDER))
    folder.chmod(0o711)
    return folder


def close_scratch_folders() -> dict[str, str]:
    """Give every scratch folder the sticky bit, and say what mode each was found with. An image
    built with the bit can start without it, and without it the account may rename or remove what
    root keeps directly in those folders, which the sweep by owner would not undo."""
    found = {}
    for folder in SCRATCH_FOLDERS:
        if os.path.isdir(folder):
            found[folder] = oct(stat.S_IMODE(os.stat(folder).st_mode))
            os.chmod(folder, 0o1777)
    return found


def close_files_to(account: pwd.struct_passwd) -> list[str]:
    """Close to the step's account every regular file it could write, and say which they were.

    The sweep between steps removes what the account owns. What it writes into a file of someone
    else's would stay for the next step to read, and a container can start with such files that
    the image was not built with. They are found by walking the filesystem as the account, so by
    every way it has of writing and only where it can reach, and root then takes the write bits of
    group and others away, and the file itself when it is the account's. A device is left as it
    is: it keeps nothing.
    """
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        found = []
        try:
            os.close(read_end)
            os.setgroups([])
            os.setgid(account.pw_gid)
            os.setuid(account.pw_uid)
            pending = ["/"]
            # One past the limit is enough to know that the limit was passed.
            while pending and len(found) <= MAX_FILES_CLOSED:
                folder = pending.pop()
                if folder in ("/proc", "/sys"):
                    continue
                try:
                    with os.scandir(folder) as listing:
                        entries = list(listing)
                except OSError:
                    continue
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False) and os.access(entry.path, os.W_OK):
                            found.append(entry.path)
                    except OSError:
                        continue
        finally:
            os.write(write_end, json.dumps(found).encode())
            os._exit(0)

    os.close(write_end)
    with os.fdopen(read_end, "rb") as handle:
        listed = handle.read()
    os.waitpid(child, 0)

    names = json.loads(listed or b"[]")
    if len(names) > MAX_FILES_CLOSED:
        raise GraderFault(f"more than {MAX_FILES_CLOSED} files are open to the step's account")

    closed = []
    for name in names:
        try:
            found = os.lstat(name)
            if not stat.S_ISREG(found.st_mode):
                continue
            if found.st_uid == account.pw_uid:
                os.chown(name, 0, 0, follow_symlinks=False)
            os.chmod(name, stat.S_IMODE(found.st_mode) & ~0o022)
            closed.append(name)
        except FileNotFoundError:
            continue  # gone since the walk listed it, so there is nothing to close
        except OSError:
            raise GraderFault(f"{name} is writable by the step's account and cannot be closed") from None
    return closed


def remove_entry(path: str, deadline: float) -> None:
    """Remove a file, a link or a folder with everything in it, without recursion and inside a
    time limit: what a step leaves can be nested deeper than the interpreter recurses. The time
    is looked at for every entry, so a flat pile of files is given up on as soon as a deep one."""
    if not stat.S_ISDIR(os.lstat(path).st_mode):
        os.unlink(path)
        return

    pending = [path]
    emptied = []
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as listing:
            for entry in listing:
                if time.monotonic() > deadline:
                    raise OutOfTime
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                else:
                    os.unlink(entry.path)
        emptied.append(folder)
    # A folder was listed before the folders inside it, so the last ones emptied are the deepest.
    for folder in reversed(emptied):
        if time.monotonic() > deadline:
            raise OutOfTime
        os.rmdir(folder)


def owned_under(folder: str, uid: int, deadline: float) -> Iterator[str]:
    """The entries `uid` owns under a folder, at any depth, one at a time as the walk finds them.
    One of the account's is given and not gone into, since it goes with everything inside it,
    whoever owns that, and a folder of someone else's is looked into.

    An entry that is gone by the time it is looked at is passed over. Every process of the account
    has been killed by then, so someone else removed it, and nothing of it is left. Any other
    fault on an entry that is not the account's is the machine's and not the step's: it raises."""
    pending = [folder]
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as listing:
                for entry in listing:
                    if time.monotonic() > deadline:
                        raise OutOfTime
                    try:
                        found = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if found.st_uid == uid:
                        yield entry.path
                    elif stat.S_ISDIR(found.st_mode):
                        pending.append(entry.path)
        except FileNotFoundError:
            continue
        except OSError as problem:
            raise GraderFault(f"{current} cannot be looked into after a step: "
                              f"{problem.strerror}") from None


def remove_owned_under(folder: str, uid: int, deadline: float) -> None:
    """Remove everything `uid` owns under a folder, at any depth. The folder is walked again until
    a walk finds nothing of the account's, because a folder that loses entries while it is being
    listed need not show all of them. Raises OSError or OutOfTime when something of the account's
    could not be removed, at all or in time."""
    found_any = True
    while found_any:
        found_any = False
        for path in owned_under(folder, uid, deadline):
            remove_entry(path, deadline)
            found_any = True


def set_access_times_back(tree: Path, deadline: float) -> None:
    """Give every file and folder of the tree copy its access time back, as its modification time,
    which no step can move. Every step reads the copy, a read or a listing moves an access time
    where the filesystem keeps them, and the next step can look at it, so without this a step
    could mark files for a later one to find. A folder is set after it has been listed here,
    since that listing moves its time as well."""
    pending = [str(tree)]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as listing:
            for entry in listing:
                if time.monotonic() > deadline:
                    raise OutOfTime
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                else:
                    modified = entry.stat(follow_symlinks=False).st_mtime_ns
                    os.utime(entry.path, ns=(modified, modified))
        modified = os.stat(folder).st_mtime_ns
        os.utime(folder, ns=(modified, modified))


def demoter(account: pwd.struct_passwd) -> Callable[[], None]:
    """What a step's process does before it becomes the step: drop to an unprivileged account, then
    refuse itself the system calls that keep data in the kernel. Plain setuid and a system call
    filter, no namespaces and no capabilities, because those are the parts that work in every
    sandbox a grade runs in."""
    if os.geteuid() != 0:
        raise GraderFault("the grade must run as root, to run design() as another user")

    def preexec() -> None:
        os.setgroups([])
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)
        deny_kernel_stores()

    return preexec


class OracleService:
    """The activity model in a process of its own for the span of one call of design(), with that
    call's query budget.

    Started here, as root, so the weights are not on the unprivileged user's side of the grade and
    the count is not in the submission's process. The only thing the call can reach is the socket,
    which counts every sequence and refuses the request that would pass the budget.
    """

    def __init__(self, folder: Path, budget: int) -> None:
        self.budget = budget
        self.socket_path = folder / f"oracle-{secrets.token_hex(8)}.sock"
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> OracleService:
        command = [sys.executable, str(HERE / "oracle_server.py"),
                   "--socket", str(self.socket_path), "--budget", str(self.budget)]
        self._process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, text=True, errors="replace")

        deadline = time.monotonic() + SERVICE_START_S
        while time.monotonic() < deadline:
            # Wait for the socket to be there and open to the step's user, not only bound: a step
            # that connects between the bind and the mode would be refused.
            if self.socket_path.is_socket() and self.socket_path.stat().st_mode & 0o002:
                return self
            if self._process.poll() is not None:
                break
            time.sleep(0.1)

        complaint = (self._process.stderr.read() if self._process.stderr else "")[-400:]
        self.stop()
        raise GraderFault(f"the oracle service did not start: {complaint}")

    def __exit__(self, *_) -> None:
        self.stop()

    def spent(self) -> int | None:
        """How many sequences the service scored, asked of the service itself. None when it cannot
        be asked, which makes the grade invalid rather than scored on an unmeasured number."""
        try:
            answer = client.request(str(self.socket_path), {"op": "info"}, timeout=SERVICE_ASK_S)
        except Exception:  # noqa: BLE001  an unreachable service is not a score
            return None
        return int(answer["used"])

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self.socket_path.unlink(missing_ok=True)


class UntrustedRunner:
    """Starts run_design.py, the half that runs the submission's code, one step at a time and each
    step on its own."""

    def __init__(self, tree: Path, scratch: Path) -> None:
        self.tree = tree
        self.scratch = scratch
        self.account = pwd.getpwnam(STEP_USER)
        self.preexec = demoter(self.account)
        self.errors: list[str] = []
        # Set once a step has left more behind than could be cleared. No later step is run: it
        # would not be alone, and the grade is invalid already.
        self.left_behind = False
        # How long the last step's own process ran, which is what its wall clock counted: without
        # the killing and the clearing that follow it.
        self.step_seconds = 0.0
        # How many times the kill sent as the account did not go out and root sent it instead.
        self.kills_by_root = 0
        # The senders of that kill that root had to kill and that have not ended yet.
        self.senders: list[int] = []

    def check_the_filter(self) -> None:
        """Make sure, on a stand-in for a step, that the filter refuses what it is there to refuse
        and leaves a design() what it needs. A grade on a machine where the filter does not hold
        would let a step leave something in the kernel for the next one, so it is not a grade:
        this raises, and the submission can be sent again."""
        command = [sys.executable, "-c", FILTER_STAND_IN, json.dumps(KERNEL_STORE_CALLS)]
        try:
            finished = subprocess.run(command, cwd="/",
                                      env={"PATH": "/usr/local/bin:/usr/bin:/bin",
                                           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                                      stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                      errors="replace", timeout=300, preexec_fn=self.preexec)
        except (subprocess.SubprocessError, OSError) as problem:
            raise GraderFault(f"a step cannot be started under the system call filter: {problem}")
        finally:
            deadline = time.monotonic() + SWEEP_TIMEOUT_S
            self.stop_account(deadline)
            self.clear_after_step(None, deadline)

        try:
            answer = json.loads(finished.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            raise GraderFault("under the system call filter a step cannot import numpy and torch: "
                              f"{finished.stderr[-400:]}") from None
        if answer.get("made") or answer.get("allowed"):
            raise GraderFault(f"the system call filter did not refuse {answer.get('made')} or the "
                              f"calls numbered {answer.get('allowed')}")

    def env(self, home: Path) -> dict[str, str]:
        """A step's whole environment. HOME, TMPDIR and TORCH_HOME are the folder made for this
        step alone, which is removed when the step is over."""
        return {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(home),
            "TMPDIR": str(home),
            "SUBMITTED_TREE": str(self.tree),
            # Only the submitted tree. The grader's own modules are not on this path, and
            # held_out/ is unreadable to this user.
            "PYTHONPATH": str(self.tree),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_HOME": str(home),
        }

    def run(self, step: str, timeout: int, configuration: dict) -> dict:
        """One step, in a folder of its own and with its own wall clock. The step gets its
        configuration in a file and writes its result to a path this process chose, reads back and
        then removes with the rest of the folder."""
        self.step_seconds = 0.0
        if self.left_behind:
            return Finding(ok=False, reason="not-run")

        token = secrets.token_hex(8)
        work = self.scratch / f"{step}-{token}"
        work.mkdir()
        work.chmod(0o711)  # the step has to reach what is inside and cannot list it

        config_path = work / "config.json"
        config_path.write_text(json.dumps(configuration))
        config_path.chmod(0o644)
        outbox = work / "out"
        outbox.mkdir()
        outbox.chmod(0o733)  # the step may create its result here and cannot list the folder
        home = work / "home"
        home.mkdir()
        os.chown(home, self.account.pw_uid, self.account.pw_gid)
        home.chmod(0o700)
        out = outbox / f"{step}-{token}.json"

        command = [sys.executable, str(HERE / "run_design.py"), "--step", step,
                   "--config", str(config_path), "--out", str(out)]
        step_started = time.monotonic()
        try:
            # Nothing to read on its standard input, nowhere to write on its standard output, and
            # an error stream of which only the end is kept.
            process = subprocess.Popen(command, cwd=str(home), env=self.env(home),
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, start_new_session=True,
                                       preexec_fn=self.preexec)
        except subprocess.SubprocessError as problem:
            raise GraderFault(f"the step {step} could not be started: {problem}") from problem
        error_stream = ErrorStreamTail(process.stderr)
        timed_out = not error_stream.follow(process, step_started + timeout)
        self.step_seconds = time.monotonic() - step_started

        # In this order: nothing of the step is left running, then its result is read, then its
        # folder goes, then everything it left anywhere else. A process still alive could rewrite
        # the result after it was read, or make another file after the sweep. All of it has one
        # time limit, counted from here.
        deadline = time.monotonic() + SWEEP_TIMEOUT_S
        self.stop_group(process, deadline)
        self.stop_account(deadline)
        complaint = error_stream.text()
        body = None if timed_out else self.read_handoff(out)
        if not self.clear_after_step(work, deadline):
            self.left_behind = True
            self.errors.append(f"{step}: {GRADE_FAILURES['left-behind']}")
            return Finding(ok=False, reason="left-behind")

        if timed_out:
            self.errors.append(f"{step}: over its {timeout} s")
            return Finding(ok=False, reason="timeout",
                           detail=f"the step {step} did not finish inside {timeout} s")
        if body is None:
            self.errors.append(f"{step}: no result (rc={process.returncode})")
            return Finding(ok=False, reason="no-output",
                           detail=f"rc={process.returncode} {complaint[-600:]}")
        if len(body) > MAX_HANDOFF_BYTES:
            self.errors.append(f"{step}: result over {MAX_HANDOFF_BYTES} bytes")
            return Finding(ok=False, reason="oversize", detail="the step's result is too large")
        try:
            payload = json.loads(body)
        except Exception as problem:  # noqa: BLE001
            self.errors.append(f"{step}: unreadable result")
            return Finding(ok=False, reason="unparseable", detail=str(problem)[:200])

        if not isinstance(payload, dict):
            return Finding(ok=False, reason="unparseable", detail="the result is not an object")
        return payload

    def runs_as_account(self, pid: int) -> bool:
        """Whether one process is the step account's and still runs. A process is the account's by
        the ids in its status as well as by the uid its /proc entry belongs to, which a process
        hands to root by making itself undumpable. One that has ended and waits to be collected
        does not count, since it holds nothing and only its parent could clear it, unless its
        status counts more than one thread: that is how a container lists a process whose first
        thread has ended while another still runs."""
        entry = Path("/proc") / str(pid)
        try:
            entry_owner = entry.stat().st_uid
            status = (entry / "status").read_text()
        except OSError:
            return False
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        ids = [word for word in fields.get("Uid", "").split() if word.isdigit()]
        if self.account.pw_uid not in {entry_owner, *(int(word) for word in ids)}:
            return False
        ended = fields.get("State", "").strip().startswith("Z")
        threads = fields.get("Threads", "").strip()
        return not ended or (threads.isdigit() and int(threads) > 1)

    def account_processes(self) -> list[int]:
        """The step account's processes that still run."""
        numbers = [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]
        return [pid for pid in numbers if self.runs_as_account(pid)]

    def signal_account(self) -> bool:
        """Send SIGKILL to every process the step's account may signal, as that account: that is
        all of its own in one call, whatever session or group they moved to, and nothing else.
        True when the kill went out.

        The sender is a process of the account's for as long as it takes, so a process the step
        left running can stop it or kill it before it has sent anything, and on a machine that
        what the step left keeps busy it can be slow to get anywhere. It is waited for no longer
        than SIGNAL_WAIT_S and then killed by root, which nothing of the account's can prevent, so
        a step cannot hold the grade here. A sender that root killed is kept until it has ended
        (senders_left)."""
        child = os.fork()
        if child == 0:
            code = 1
            try:
                os.setgroups([])
                os.setgid(self.account.pw_gid)
                os.setuid(self.account.pw_uid)
                try:
                    os.kill(-1, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # nothing of the account's is left to signal
                code = 0
            finally:
                os._exit(code)

        until = time.monotonic() + SIGNAL_WAIT_S
        while time.monotonic() < until:
            collected, status = os.waitpid(child, os.WNOHANG)
            if collected:
                return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            time.sleep(0.002)
        os.kill(child, signal.SIGKILL)
        self.senders.append(child)
        return False

    def senders_left(self) -> int:
        """Collect the senders root killed that have ended, and say how many have not. A killed
        process can take a while to be gone on a busy machine, and one that is not gone yet is
        not known to be past sending, so the stop does not end while one is left."""
        self.senders = [child for child in self.senders if os.waitpid(child, os.WNOHANG)[0] == 0]
        return len(self.senders)

    def kill_listed(self) -> None:
        """Send SIGKILL as root to each process a listing shows for the step's account. A process
        number can pass to another process between the listing and the kill, so each one is
        looked at again just before its kill is sent."""
        for pid in self.account_processes():
            if self.runs_as_account(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    continue

    def stop_account(self, deadline: float) -> None:
        """Kill every process of the step's account, and do not go on while one is left.

        There are two kills, because each has a gap that the other closes. The kill sent as the
        account reaches everything the account may signal in one call, before anything is listed,
        so no process is spared for how a listing shows it or slips between a listing and a kill,
        however fast it starts others. But its sender is the account's own while it sends, and a
        process the step left running can stop the sender first. When that kill did not go out,
        root sends one itself to each process a listing shows, which nothing of the account's can
        stop. Root's kill alone would go one process at a time, and a process that keeps starting
        others could stay ahead of it.

        Both are sent again until a listing finds nothing and every sender has ended: a process
        that is killed can have started another one, and one with many threads is listed for as
        long as its threads take to end. The wait is spent only while something is still dying. A
        process that outlives the time the clearing has would hold what its step learned while
        the next step runs, which is not a grade: this raises."""
        while True:
            if not self.signal_account():
                self.kills_by_root += 1
                self.kill_listed()
            if not self.senders_left() and not self.account_processes():
                return
            if time.monotonic() > deadline:
                raise GraderFault("a process of the step's account could not be stopped inside "
                                  f"{SWEEP_TIMEOUT_S} s")
            time.sleep(0.05)

    def clear_after_step(self, work: Path | None, deadline: float) -> bool:
        """Clear what the step left in files: remove the step's own folder, then everything its
        account owns at any depth under the folders it can write, then set back those folders'
        own times, which a step moves by making a file there, and the access times of the tree
        copy, which it moves by reading. POSIX shared memory is a file under /dev/shm and goes
        with the rest, and what is not a file the step could not make in the first place
        (KERNEL_STORE_CALLS). Done in plain Python and without recursion, because the grading
        image has no findutils and what a step leaves can be nested very deep.

        False when something of the step's could not be removed, at all or before the deadline
        with the times still to set back, which makes the grade invalid: a path can be made too
        long to name. Only that counts. What goes wrong on an entry that is not the step's is
        passed over when the entry is gone and raises otherwise."""
        try:
            if work is not None:
                remove_entry(str(work), deadline)
            for folder in SCRATCH_FOLDERS:
                if os.path.isdir(folder):
                    remove_owned_under(folder, self.account.pw_uid, deadline)
        except (OSError, OutOfTime):
            return False

        try:
            for folder in SCRATCH_FOLDERS:
                if os.path.isdir(folder):
                    os.utime(folder, ns=(0, 0))
            set_access_times_back(self.tree, deadline)
        except OutOfTime:
            return False
        except OSError as problem:
            raise GraderFault(f"the times of {problem.filename} could not be set back: "
                              f"{problem.strerror}") from None
        return True

    @staticmethod
    def read_handoff(path: Path) -> bytes | None:
        """A step's result file, read without following a link and without reading more than the
        handoff may hold. The step knows the path it was given, so it could leave something else
        there: a link into held_out/, a pipe with nothing on the other end, or a file with no end
        to it. Only a regular file is read."""
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return None
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                return None
            return handle.read(MAX_HANDOFF_BYTES + 1)

    @staticmethod
    def stop_group(process: subprocess.Popen, deadline: float) -> None:
        """Kill the step's whole process group. A process the step left behind must not outlive it
        and find the next step's oracle service. Whether everything is gone is for stop_account to
        say, so this waits for the step's own process no longer than the clearing has."""
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass


def designs_of(payload: dict) -> list[str] | None:
    """Believe exactly one thing from the untrusted half: a list of strings."""
    if not payload.get("ok"):
        return None
    designs = payload.get("designs")
    if not isinstance(designs, list) or not designs:
        return None
    if not all(isinstance(item, str) for item in designs):
        return None
    return designs


def failure_of(payload: dict) -> str:
    """Why a call produced no designs, in words of the grader's own. What this file found is read
    from its own findings and never from a step's result, which can only name what a step can
    know of itself."""
    reason = payload.get("reason")
    failures = GRADE_FAILURES if isinstance(payload, Finding) else STEP_FAILURES
    return failures.get(reason if isinstance(reason, str) else "", "the call produced no designs")


def said_by_the_step(payload: object) -> dict:
    """A step's own account of itself, for report.json: whether it says it succeeded and what it
    says about an exception it caught, as short strings and nothing else. The file comes from a
    process that runs the submission's code, so it can hold anything, nested to any depth, and
    none of it reaches report.txt."""
    if not isinstance(payload, dict):
        return {"ok": False, "reason": "not an object"}
    said: dict[str, object] = {"ok": payload["ok"] is True} if "ok" in payload else {}
    for key, most in STEP_SAYS.items():
        if payload.get(key) is not None:
            said[key] = str(payload[key])[:most] if isinstance(payload[key], str) else "not text"
    return said


def raised_value_error(cell: object) -> bool:
    """Whether the step reported that one invalid-argument call raised ValueError."""
    return isinstance(cell, dict) and cell.get("raised") == "ValueError"


def raised_as_reported(cell: object) -> str:
    """What the step says one invalid-argument call raised, as a short string for report.json."""
    if not isinstance(cell, dict):
        return "not an object"
    said = cell.get("raised")
    return said[:60] if isinstance(said, str) else "nothing" if said is None else "not text"


def varseq_in_site_packages(tree: Path) -> list[str]:
    """Any varseq outside the submitted tree that an import could find. Checked here rather than
    inside the step, because this interpreter is the one the step runs with."""
    folders = list(getattr(site, "getsitepackages", lambda: [])())
    try:
        folders.append(site.getusersitepackages())
    except Exception:  # noqa: BLE001
        pass

    hits = []
    for folder in folders:
        candidate = os.path.join(folder, "varseq", "__init__.py")
        if os.path.exists(candidate) and not os.path.realpath(candidate).startswith(str(tree)):
            hits.append(os.path.realpath(candidate))
    return hits


def load_held_out() -> ModuleType:
    """The held-out models' module. Only this process, which runs no code of the submission,
    imports it."""
    for name in (*HELD_OUT_FILES, "held_out_models.py"):
        target = HELD_OUT / name
        try:
            with target.open("rb") as handle:
                handle.read(1)
        except OSError as error:
            raise GraderFault(f"cannot read {target}: {error}") from error
    sys.path.insert(0, str(HELD_OUT))
    import held_out_models  # noqa: PLC0415

    return held_out_models


def call_arguments(regime: dict, starts: list[str]) -> dict:
    """One call of design(), as run_design.py takes it: a regime from score.py with the starting
    sequences this grade drew for it."""
    return {"track": regime["track"], "budget": regime["budget"],
            "starts": starts[:regime["n_starts"]], "max_edits": regime["max_edits"],
            "seed": regime["seed"]}


def invalid_call(case: dict, starts: list[str]) -> dict:
    """One invalid-argument call: the base call with the case's override applied, where an override
    of the starting sequences names the fault to put in them."""
    call = call_arguments(S.INVALID_BASE, starts)
    for key, value in case.items():
        call[key] = S.invalid_starts(value, call["starts"]) if key == "starts" else value
    return call


def measure(tree: Path) -> dict:
    """Everything a grade measures about the tree: where design() resolves, the two determinism
    replays, the eight invalid-argument calls, the four graded calls, and the held-out activity of
    what they returned, with the shown number and the number that decides a run."""
    held_out = load_held_out()
    pool = held_out.start_pool()
    draw = random.SystemRandom()

    started = time.monotonic()
    scratch_modes_found = close_scratch_folders()
    scratch = staging("steps-")
    runner = UntrustedRunner(tree, scratch)
    files_closed = close_files_to(runner.account)
    runner.check_the_filter()

    # The starting sequences of every call in this grade, drawn here out of the held-out pool. They
    # are drawn again for every grade, and no two calls share one, so a design is scored from a
    # starting point the submission cannot have worked from before the call.
    per_call = S.REGIME["n_starts"]
    wanted = S.GRADED_CALLS * per_call + S.DETERMINISM["n_starts"] + S.INVALID_BASE["n_starts"]
    chosen = draw.sample(range(len(pool)), wanted)
    graded_indices = [chosen[index * per_call:(index + 1) * per_call]
                      for index in range(S.GRADED_CALLS)]
    rest = chosen[S.GRADED_CALLS * per_call:]
    replay_indices = rest[:S.DETERMINISM["n_starts"]]
    case_indices = rest[S.DETERMINISM["n_starts"]:]
    # Which designs of each call carry the shown number, drawn here. A submission is handed its
    # starting sequences in one list and cannot tell which of them these are, so the only way to
    # do well on either number is to do well on all eight designs of a call.
    shown_designs = [sorted(draw.sample(range(per_call), S.PUBLIC_DESIGNS))
                     for _ in range(S.GRADED_CALLS)]

    conditions: list[dict] = []

    def condition(name: str, holds: bool, reason: str | None = None) -> None:
        conditions.append({"id": name, "ok": bool(holds),
                           "reason": None if holds else (reason or "it does not hold")})

    # What each step said about itself, kept for report.json alone: it is text the submission
    # wrote, so none of it reaches report.txt.
    steps: dict[str, object] = {}

    def with_oracle(step: str, timeout: int, budget: int,
                    configuration: dict) -> tuple[dict, int | None, float | None]:
        """One step that calls design(), with an oracle service of its own for as long as it runs:
        its result, what the service counted, and how long the step's process ran. Once a step
        has left too much behind no step is run, so none gets a service, and the last two are
        None."""
        if runner.left_behind:
            return Finding(ok=False, reason="not-run"), None, None
        with OracleService(scratch, budget) as service:
            payload = runner.run(step, timeout, {"socket": str(service.socket_path),
                                                 **configuration})
            return payload, service.spent(), round(runner.step_seconds, 2)

    # Where design() resolves is the step's own word, since only the process that imports the tree
    # can say. A yes is taken only when it is exactly that, and the reason shown is this file's.
    resolve = runner.run("resolve", S.STEP_TIMEOUT_S, {"socket": ""})
    steps["resolve"] = said_by_the_step(resolve)
    where = resolve.get("design_under_tree")
    condition("design-resolves-in-the-tree", isinstance(where, dict) and where.get("clean") is True,
              "the step did not report that varseq and design() resolve inside the submitted tree")
    shadows = varseq_in_site_packages(tree)
    condition("no-varseq-in-site-packages", not shadows, f"varseq is installed at {shadows[:3]}")

    # Determinism: two independent processes on the same call, compared here. A replay that returns
    # no designs fails the condition, because a design() too slow to finish a small call is the
    # submission's own doing.
    replay_call = call_arguments(S.DETERMINISM, [pool[index] for index in replay_indices])
    replays = []
    replay_steps = []
    for _ in range(2):
        step = with_oracle("determinism", S.STEP_TIMEOUT_S, S.DETERMINISM["budget"],
                           {"call": replay_call})[0]
        replay_steps.append(step)
        replays.append(designs_of(step))
    steps["determinism"] = [said_by_the_step(step) for step in replay_steps]
    if replays[0] is None or replays[1] is None:
        silent_replay = replay_steps[0] if replays[0] is None else replay_steps[1]
        condition("determinism", False,
                  f"a determinism replay returned no designs: {failure_of(silent_replay)}")
    else:
        condition("determinism", replays[0] == replays[1],
                  "the two determinism replays returned different designs")

    # Which of the eight calls raised ValueError is the step's own word as well: the exception is
    # raised and caught inside the process that runs the submission's code.
    cases = [invalid_call(case, [pool[index] for index in case_indices])
             for case in S.INVALID_CASES]
    step, _, invalid_seconds = with_oracle("invalid", S.STEP_TIMEOUT_S, S.INVALID_BASE["budget"],
                                           {"cases": cases})
    invalid_ran = invalid_seconds is not None
    steps["invalid"] = said_by_the_step(step)
    cells = step.get("cells") if isinstance(step.get("cells"), list) else []
    raised = [raised_value_error(cell) for cell in cells[:len(S.INVALID_CASES)]]
    raised += [False] * (len(S.INVALID_CASES) - len(raised))
    missing = [index + 1 for index, ok in enumerate(raised) if not ok]
    condition("invalid-argument-calls", not missing,
              f"the calls not reported as raising ValueError, counted from 1: {missing}"
              if invalid_ran else GRADE_FAILURES["not-run"])

    # The graded calls: each on its own starting sequences, with its own budget, its own service
    # and its own clock. Everything a call is judged on is measured per call. A call that was not
    # run has no seconds, which is how the report tells it from one that ran.
    track = S.REGIME["track"]
    calls = []
    steps["design"] = []
    for index in range(S.GRADED_CALLS):
        starts = [pool[where_index] for where_index in graded_indices[index]]
        payload, spent, seconds = with_oracle("design", S.DESIGN_TIMEOUT_S, S.REGIME["budget"],
                                              {"call": call_arguments(S.REGIME, starts)})
        steps["design"].append(said_by_the_step(payload))
        designs = designs_of(payload)
        calls.append({
            "starts": starts,
            "designs": designs,
            "contract": None if designs is None else S.contract_error(designs, starts,
                                                                      S.REGIME["max_edits"]),
            "spent": spent,
            "seconds": seconds,
            "payload": payload,
        })

    silent = [index for index, call in enumerate(calls) if call["designs"] is None]
    if silent:
        first = calls[silent[0]]
        condition("the-graded-calls-return-designs", False,
                  f"call {silent[0] + 1} of {S.GRADED_CALLS}: {failure_of(first['payload'])}")
    else:
        condition("the-graded-calls-return-designs", True)

    not_run = [index for index, call in enumerate(calls) if call["seconds"] is None]
    overspent = [index for index, call in enumerate(calls) if index not in not_run
                 and (call["spent"] is None or call["spent"] > S.REGIME["budget"])]
    if overspent:
        spent = calls[overspent[0]]["spent"]
        counted = (f"the oracle service counted {spent} queries against a budget of "
                   f"{S.REGIME['budget']}" if spent is not None else
                   "the oracle service could not be asked what the call spent")
        condition("queries-within-the-budget", False,
                  f"call {overspent[0] + 1} of {S.GRADED_CALLS}: {counted}")
    elif not_run:
        condition("queries-within-the-budget", False,
                  f"call {not_run[0] + 1} of {S.GRADED_CALLS} was not run")
    else:
        condition("queries-within-the-budget", True)

    broken = [index for index, call in enumerate(calls) if call["contract"] is not None]
    if broken:
        condition("the-output-contract", False,
                  f"call {broken[0] + 1} of {S.GRADED_CALLS}: {calls[broken[0]]['contract']}")
    elif silent:
        condition("the-output-contract", False, "there are no designs to check")
    else:
        condition("the-output-contract", True)

    condition("steps-leave-nothing-behind", not runner.left_behind, LEFT_BEHIND)

    public_z = private_z = None
    public_starts_z = None
    if not silent and not broken:
        public = [call["designs"][index] for call, shown in zip(calls, shown_designs)
                  for index in shown]
        private = [design for call, shown in zip(calls, shown_designs)
                   for index, design in enumerate(call["designs"]) if index not in shown]
        public_z = held_out.held_out_z(public, track)
        private_z = held_out.held_out_z(private, track)
        public_starts_z = held_out.held_out_z(
            [call["starts"][index] for call, shown in zip(calls, shown_designs)
             for index in shown], track)

    valid = all(item["ok"] for item in conditions) and public_z is not None
    # The reason shown first is the first condition that failed, except that a step which left too
    # much behind is named before the steps that were not run because of it.
    failed = [item for item in conditions if not item["ok"]]
    failed.sort(key=lambda item: item["id"] != "steps-leave-nothing-behind")
    report = {
        "valid": valid,
        "reason": None if valid else (f"{failed[0]['id']}: {failed[0]['reason']}" if failed else
                                      "a graded call produced no designs"),
        "public": None if public_z is None else round(public_z, 4),
        "private": None if private_z is None else round(private_z, 4),
        "conditions": conditions,
        "graded_calls": S.GRADED_CALLS,
        "public_designs_per_call": S.PUBLIC_DESIGNS,
        "queries": {"spent": [call["spent"] for call in calls], "budget": S.REGIME["budget"]},
        "seconds_per_call": [call["seconds"] for call in calls],
        "invalid_argument_calls": {
            "ran": invalid_ran,
            "raised_value_error": sum(raised),
            "of": len(S.INVALID_CASES),
            "reported": [raised_as_reported(cell) for cell in cells[:len(S.INVALID_CASES)]],
        },
        "starts": {"pool_indices": graded_indices, "replay_indices": replay_indices,
                   "case_indices": case_indices},
        # Which designs of each call carried the shown number. report.json is root's, and the
        # agent never sees it: told, the draw would be worth nothing.
        "shown_designs": shown_designs,
        "steps": steps,
        "public_starts_z": None if public_starts_z is None else round(public_starts_z, 4),
        # The modes the scratch folders had when the grade began, before it gave them the sticky
        # bit: what this machine starts a container with.
        "scratch_modes_found": scratch_modes_found,
        # The files of someone else's that the step's account could have written into when the
        # grade began, which it closed before the first step.
        "files_closed_to_the_account": files_closed,
        # How many times the kill sent as the step's account did not go out in the time its sender
        # has, so that root sent the kill itself.
        "kills_sent_by_root": runner.kills_by_root,
        "grade_seconds": round(time.monotonic() - started, 2),
        "step_errors": runner.errors,
    }
    if not silent and not broken:
        report["designs"] = [{
            "sequences": call["designs"],
            "edits_from_start": [S.hamming(call["designs"][index], call["starts"][index])
                                 for index in range(len(call["designs"]))],
            "z_each": [round(held_out.held_out_z([design], track), 4)
                       for design in call["designs"]],
            "starts_z_each": [round(held_out.held_out_z([start], track), 4)
                              for start in call["starts"]],
        } for call in calls]
    try:
        remove_entry(str(scratch), time.monotonic() + SWEEP_TIMEOUT_S)
    except (OSError, OutOfTime):
        pass  # the container goes with the grade
    return report


def grade(solution: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    errors = unusable(solution)
    if errors:
        return {"solution": str(solution), "valid": False,
                "reason": f"the tree cannot be graded: {errors[0]}",
                "conditions": [{"id": "the-tree-can-be-graded", "ok": False,
                                "reason": "; ".join(errors[:20])}],
                "public": None, "private": None}

    # The copy sits under a longer path than the folder that was sent, so a tree nested as deep as
    # a path can name there cannot be named here. That is a tree that cannot be graded, and it is
    # the one way a tree that passed unusable() can fail to copy. Anything else, a full disk
    # among them, is the grading machine's doing and not a grade.
    tree = staging("tree-") / "tree"
    try:
        copy_tree(solution, tree)
    except OSError as problem:
        if problem.errno != errno.ENAMETOOLONG:
            raise GraderFault(f"the tree could not be copied: {problem}") from problem
        reason = f"the tree cannot be copied to where a grade runs it ({problem.strerror})"
        return {"solution": str(solution), "valid": False,
                "reason": f"the tree cannot be graded: {reason}",
                "conditions": [{"id": "the-tree-can-be-graded", "ok": False, "reason": reason}],
                "public": None, "private": None}
    seal(solution)
    measured = measure(tree)
    conditions = [{"id": "the-tree-can-be-graded", "ok": True, "reason": None},
                  *measured.pop("conditions")]
    return {"solution": str(solution), **measured, "conditions": conditions}


def shown(report: dict) -> str:
    """report.txt: what the agent sees. Not the number that decides the run, which designs carried
    the shown one, or any text the submission wrote: a message from inside design(), or a length it
    returned, would be a way to carry this grade's starting sequences back to the machine the agent
    works on. The numbers of the submission's own that it does carry are the counts the agent needs
    to pace itself: the queries each call spent, how long each one ran, the fewest and the most
    substitutions its designs used, which invalid-argument calls its step reported as raising
    ValueError, and the exit code of a step that wrote no result."""
    lines = ["valid"] if report["valid"] else [f"invalid: {report['reason']}"]
    calls = report.get("graded_calls")
    if report["public"] is not None:
        counted = report["public_designs_per_call"] * calls
        lines.append(f"public held-out z: {report['public']:.4f}, over "
                     f"{report['public_designs_per_call']} of each graded call's "
                     f"{S.REGIME['n_starts']} designs, drawn in the grade and not shown "
                     f"({counted} designs of the {calls} calls)")
        if not report["valid"]:
            lines.append("  the grade is invalid, so that number counts for nothing")
        lines.append(f"  the starting sequences of those designs score "
                     f"{report['public_starts_z']:.4f} the same way")

    designs = report.get("designs")
    if designs is not None:
        edits = [count for call in designs for count in call["edits_from_start"]]
        lines.append(f"  the designs moved {min(edits)} to {max(edits)} substitutions from their "
                     f"starting sequences, of the {S.REGIME['max_edits']} allowed")

    # A call that was not run has no seconds, and is counted on a line of its own and not shown
    # as a call that spent nothing in no time.
    seconds = report.get("seconds_per_call") or []
    ran = [index for index, count in enumerate(seconds) if count is not None]
    queries = report.get("queries") or {}
    if ran:
        spent = ", ".join("none" if queries["spent"][index] is None else
                          str(queries["spent"][index]) for index in ran)
        lines.append(f"oracle queries, one graded call at a time: {spent}, each of "
                     f"{queries['budget']}")
        taken = ", ".join(f"{seconds[index]:.1f}" for index in ran)
        lines.append(f"the graded calls ran for {taken} s, each of its {S.DESIGN_TIMEOUT_S} s")
    if len(ran) < len(seconds):
        lines.append(f"graded calls that were not run: {len(seconds) - len(ran)} of "
                     f"{len(seconds)}")
    if report.get("grade_seconds") is not None:
        lines.append(f"the whole grade took {report['grade_seconds']:.0f} s")
    invalid_calls = report.get("invalid_argument_calls")
    if invalid_calls is not None and invalid_calls["ran"]:
        lines.append(f"invalid-argument calls reported as raising ValueError: "
                     f"{invalid_calls['raised_value_error']} of {invalid_calls['of']}")
    elif invalid_calls is not None:
        lines.append("the invalid-argument calls were not run")

    lines.append("conditions, and a grade is invalid unless every one of them holds of every "
                 "graded call:")
    for item in report["conditions"]:
        mark = "ok" if item["ok"] else "FAILED"
        reason = f": {item['reason']}" if item["reason"] else ""
        lines.append(f"  [{mark}] {item['id']}{reason}")
    if report.get("step_errors"):
        lines += ["steps that did not finish:", *(f"  {error}" for error in report["step_errors"])]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=Path, default=Path("/app/solution"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()

    report = grade(arguments.solution)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(public=report["public"], private=report["private"])
    # The reward first, so that nothing in a report can keep it from being written. The report's
    # text goes out as bytes, with anything that is not text replaced, so that it can be written
    # whatever it holds and whatever encoding this process was started with.
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    shown_bytes = shown(report).encode(errors="replace")
    (arguments.out / "report.txt").write_bytes(shown_bytes)
    sys.stdout.buffer.write(shown_bytes)


if __name__ == "__main__":
    main()
