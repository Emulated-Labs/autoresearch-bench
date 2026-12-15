"""The account the measured process runs under: its processes, their memory and its files, as the
grader reads and ends them from outside.

When the grader is root, the measured process is dropped to `nobody`, an account that owns nothing
in the image. Everything of that account is then the library's doing, wherever it went: a process
that left the measured process's tree, a file in any folder the account can write. So a session can
be policed by account, and what one session leaves behind can be removed before the next starts:
`end_processes` kills what the account still runs and `clear_files` removes what it owns, and both
raise when something is left. When the grader is not root (a library's author measuring on their
own machine), there is no second account: the library runs as the author, and only the session's
own work folder is emptied.

Root sees less of another account's process in a grading container than on a plain Linux machine:
it cannot read the process's executable or look at its open files. So nothing here depends on
either. A reading that fails for any reason other than the process being gone is raised, never
taken for "nothing there".

Processes are read from /proc by hand, since a listing can be wrong about one case. A process whose
first thread has ended while another still runs is listed as a zombie: its status says `State: Z`
with `Threads` over 1, its resident set reads 0, and it has no command line. It is still running
and still holds its memory, so here it counts as running (`has_ended` is a zombie with one thread
only), and its memory is read from a thread of it that still runs: /proc/<thread number>/status is
readable under the thread's own number, its `Tgid` is the process and its `VmRSS` the whole
process's.
"""

from __future__ import annotations

import errno
import hashlib
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

# An account as (user id, group id).
Account = tuple[int, int]

# How long the account's processes are killed and looked for before what is left is a fault.
STOP_SECONDS = 60.0
STOP_PAUSE_SECONDS = 0.1
# How long the process that sends the kill as the account is waited for before root kills it.
SENDER_SECONDS = 1.0
# What that process runs: a kill to everything the account may signal. With nothing left to
# signal the call fails, which is as good as sent.
KILL_ALL = """
import os, signal
try:
    os.kill(-1, signal.SIGKILL)
except ProcessLookupError:
    pass
"""
# How often the threads of a running process are listed, to know them should its first one end.
THREAD_LISTING_SECONDS = 1.0
# Mounts nothing can be kept in: the kernel's own views.
KERNEL_MOUNTS = {"proc", "sysfs", "devpts", "cgroup", "cgroup2", "mqueue", "debugfs", "tracefs"}
# How much of a file is read to tell whether it changed.
DIGEST_BYTES = 16 * 1024 * 1024
# How many folders deep below a mount point the walk for the account's files goes. No folder of the
# images comes near it, and a library's caches stay far above it.
WALK_DEPTH = 64


class SessionError(RuntimeError):
    """A session broke. When the measured process died while the library's code ran, that is the
    library's failure (measure.py `session_failure` tells), and otherwise the grader's."""


class MeasuringFault(SessionError):
    """The measuring itself failed, which is never the library's failure: a reading of a process,
    of the memory or of the files could not be taken, or the library could not be given an account
    of its own. A grade that meets one stops and has no result."""


class LeftBehind(MeasuringFault):
    """Something of the measured account could not be ended or removed, or a file it can write
    changed: the next session would not start from nothing."""


def measured_account() -> Account | None:
    """The account a root grader runs the measured process under (`nobody`), or None when the
    grader is not root and has no account to drop to. A root grader that cannot drop is a fault:
    the library would run as root, which could read the held-out prompts."""
    if os.geteuid() != 0:
        return None
    if shutil.which("setpriv") is None:
        raise MeasuringFault("setpriv is missing, so the library cannot run under its own account")
    entry = pwd.getpwnam("nobody")
    return entry.pw_uid, entry.pw_gid


def as_account(command: list[str], account: Account) -> list[str]:
    """The command run as the account, with no extra groups, no capabilities and no way to gain
    privileges."""
    return [
        "setpriv",
        "--reuid",
        str(account[0]),
        "--regid",
        str(account[1]),
        "--clear-groups",
        "--inh-caps=-all",
        "--no-new-privs",
        *command,
    ]


# What reading a /proc file raises when the process or thread is not there (any more). Any other
# error is not "gone" and is not turned into it.
GONE = (FileNotFoundError, ProcessLookupError)


def status(number: int | str) -> dict[str, str] | None:
    """The fields of /proc/<number>/status, for a process or a thread, or None when nothing has
    the number (or it ended between a listing and this read)."""
    try:
        text = Path(f"/proc/{number}/status").read_text()
    except GONE:
        return None
    pairs = (line.split(":", 1) for line in text.splitlines() if ":" in line)
    return {name: value.strip() for name, value in pairs}


def thread_count(fields: dict[str, str]) -> int:
    try:
        return int(fields.get("Threads", "1"))
    except ValueError:
        return 1


def is_zombie(fields: dict[str, str]) -> bool:
    return fields.get("State", "").startswith("Z")


def has_ended(fields: dict[str, str]) -> bool:
    """Whether a process has ended and only waits to be collected: a zombie with one thread."""
    return is_zombie(fields) and thread_count(fields) <= 1


def is_half_ended(fields: dict[str, str]) -> bool:
    """Whether a process's first thread has ended while another still runs. It is listed as a
    zombie and is not one."""
    return is_zombie(fields) and thread_count(fields) > 1


def owners(number: int | str, fields: dict[str, str]) -> set[int]:
    """The user ids a process runs under: those of its status, and the user its /proc entry
    belongs to, which a process can turn into root by making itself undumpable."""
    found = {int(value) for value in fields.get("Uid", "").split() if value.isdigit()}
    try:
        found.add(os.stat(f"/proc/{number}").st_uid)
    except GONE:
        pass
    return found


def processes() -> dict[int, dict[str, str]]:
    """The status of every process listed in /proc, by process id."""
    found = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            fields = status(name)
            if fields is not None:
                found[int(name)] = fields
    return found


def account_processes(account: Account) -> list[int]:
    """The processes of the account that still run (a half-ended one included)."""
    return [
        pid
        for pid, fields in processes().items()
        if account[0] in owners(pid, fields) and not has_ended(fields)
    ]


def is_running_as(pid: int, account: Account) -> bool:
    """Whether a process is the account's and still runs (a half-ended one included)."""
    fields = status(pid)
    return fields is not None and account[0] in owners(pid, fields) and not has_ended(fields)


def kill_listed(account: Account) -> None:
    """Send SIGKILL, as root, to each process a listing shows for the account. A process number
    can pass to another process between the listing and the kill, so each one is looked at again
    right before its kill is sent."""
    for pid in account_processes(account):
        if is_running_as(pid, account):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue


def end_processes(account: Account) -> int:
    """Kill every process the account still has, whatever session or group it moved to, and do
    not return while one is left. Returns in how many rounds root had to do the killing itself.

    There are two kills, because each has a gap the other closes. The first is sent as the account
    itself to everything it may signal, which is all of its own and nothing else, in one call: no
    process is spared for how a listing shows it, slips between a listing and a kill, or forks its
    way out. But its sender is the account's own while it sends, so a process the library left
    running can stop or kill the sender before the kill is out. The sender is therefore waited for
    SENDER_SECONDS at most and then killed by root, which nothing of the account's can prevent, and
    whenever its kill did not go out, root kills each process a listing shows for the account.

    Both go out before anything is looked at and again before every look, since a killed process
    is not gone at once, until a listing finds nothing and every sender root killed has been
    collected. What outlasts STOP_SECONDS of that is a fault of the grade."""
    command = as_account([sys.executable, "-I", "-c", KILL_ALL], account)
    nowhere = subprocess.DEVNULL
    deadline = time.monotonic() + STOP_SECONDS
    killed_senders: list[subprocess.Popen] = []
    rounds_by_root = 0
    while True:
        sender = subprocess.Popen(
            command,
            env={"PATH": os.defpath},
            stdin=nowhere,
            stdout=nowhere,
            stderr=nowhere,
        )
        try:
            sent = sender.wait(timeout=SENDER_SECONDS) == 0
        except subprocess.TimeoutExpired:
            sender.kill()
            killed_senders.append(sender)
            sent = False
        if not sent:
            rounds_by_root += 1
            kill_listed(account)

        killed_senders = [process for process in killed_senders if process.poll() is None]
        left = account_processes(account)
        if not left and not killed_senders:
            return rounds_by_root
        if time.monotonic() > deadline:
            raise LeftBehind(
                f"processes of the measured account were still running {STOP_SECONDS:.0f} s after "
                f"they were killed: {left[:10]}"
            )
        time.sleep(STOP_PAUSE_SECONDS)


class Threads:
    """The memory of processes, read so that a half-ended one is still counted. While a process
    runs, its threads are listed now and then and remembered. Once its first thread has ended, its
    resident set is read from a remembered thread that still runs, or else from any number given
    out since the process started that turns out to be a thread of it."""

    def __init__(self):
        self._known: dict[int, list[int]] = {}
        self._listed: dict[int, float] = {}
        self._running: dict[int, int] = {}
        self._none_until: dict[int, float] = {}

    def resident_bytes(self, pid: int) -> int:
        """The resident set of a process now, 0 once it is gone."""
        fields = status(pid)
        if fields is None or has_ended(fields):
            return 0
        if is_half_ended(fields):
            return self._half_ended_bytes(pid)
        self._remember(pid)
        return resident_bytes(fields)

    def _remember(self, pid: int) -> None:
        now = time.monotonic()
        if now - self._listed.get(pid, -THREAD_LISTING_SECONDS) < THREAD_LISTING_SECONDS:
            return
        self._listed[pid] = now
        try:
            self._known[pid] = [int(name) for name in os.listdir(f"/proc/{pid}/task")]
        except GONE:
            pass

    def _half_ended_bytes(self, pid: int) -> int:
        thread = self._running.get(pid)
        if thread is None or not is_running_thread(thread, pid):
            thread = self._find(pid)
        if thread is None:
            self._running.pop(pid, None)
            return 0
        self._running[pid] = thread
        fields = status(thread)
        return resident_bytes(fields) if fields else 0

    def _find(self, pid: int) -> int | None:
        """A thread of the process that still runs: one its task folder lists, where the kernel
        keeps that folder for such a process (a grading container does not), one of those
        remembered, else one of the numbers given out since the process got its own. Looking
        through the numbers takes a moment, so a search that found none is not repeated for a
        second."""
        try:
            listed = [int(name) for name in os.listdir(f"/proc/{pid}/task")]
        except GONE:
            listed = []
        for thread in [*listed, *self._known.get(pid, [])]:
            if is_running_thread(thread, pid):
                return thread
        if listed:
            return None  # the kernel listed every thread, and none of them runs
        now = time.monotonic()
        if now < self._none_until.get(pid, 0.0):
            return None
        for thread in numbers_since(pid):
            if is_running_thread(thread, pid):
                return thread
        self._none_until[pid] = now + 1.0
        return None


def resident_bytes(fields: dict[str, str]) -> int:
    """The resident set a status gives (`VmRSS`, in kB), in bytes."""
    try:
        return int(fields.get("VmRSS", "0 kB").split()[0]) * 1024
    except (ValueError, IndexError):
        return 0


def is_running_thread(number: int, pid: int) -> bool:
    """Whether the number is a thread of the process that has not ended."""
    fields = status(number)
    return fields is not None and fields.get("Tgid") == str(pid) and not is_zombie(fields)


def newest_number() -> int:
    """The number the kernel gave out last: that of a thread started here just now. Processes and
    threads are numbered from one counter."""
    numbers: list[int] = []
    thread = threading.Thread(target=lambda: numbers.append(threading.get_native_id()))
    thread.start()
    thread.join()
    return numbers[0]


def highest_number() -> int:
    try:
        return int(Path("/proc/sys/kernel/pid_max").read_text())
    except (OSError, ValueError):
        return 4194304


def numbers_since(pid: int) -> Iterator[int]:
    """Every number a thread of the process can have, the likely ones first: those given out since
    the process got its own, which start again at 1 when they reach the highest."""
    newest = newest_number()
    if newest > pid:
        yield from range(pid + 1, newest + 1)
    else:
        yield from range(pid + 1, highest_number() + 1)
        yield from range(1, newest + 1)


def mounts() -> list[tuple[str, str, list[str]]]:
    """Every mounted filesystem as (mount point, kind, options)."""
    found = []
    for line in Path("/proc/mounts").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            found.append((parts[1], parts[2], parts[3].split(",")))
    return found


def is_under(path: str, folders: Iterable[str]) -> bool:
    return any(path == folder or path.startswith(folder.rstrip("/") + "/") for folder in folders)


def model_mount(cache: Path) -> Path:
    """The mount the model cache is on, or the cache folder itself when it is on the root
    filesystem. It is read-only to the measured account and is never walked or touched."""
    folder = cache.resolve()
    while folder != folder.parent:
        if os.path.ismount(folder):
            return folder
        folder = folder.parent
    return cache.resolve()


class Survey:
    """What one walk over the writable mounts finds about an account: the entries it owns, the
    folders it can write that are not its own, the regular files it can write that are not its
    own, each with a digest of its content, and the folders of its own that were too deep to walk
    (`walk`)."""

    def __init__(self):
        self.owned: list[str] = []
        self.writable_folders: list[str] = []
        self.writable_files: dict[str, str] = {}
        self.too_deep: list[str] = []


def digest(path: str) -> str:
    """The size of a file and a hash of its first DIGEST_BYTES. A file that cannot be read is a
    fault: whether it changed could not be told."""
    try:
        with open(path, "rb") as handle:
            content = handle.read(DIGEST_BYTES)
            size = os.fstat(handle.fileno()).st_size
    except OSError as error:
        raise LeftBehind(
            f"{path}, which the measured account can write, cannot be read: {error}"
        ) from error
    return f"{size}:{hashlib.sha256(content).hexdigest()}"


def walk(
    top: str,
    account: Account,
    found: Survey,
    mount_points: set[str],
    closed_folders: list[str],
) -> None:
    """Note, as root, the entries under one folder in `found`, walking with a list of the folders
    still to look into rather than by recursion. Mount points and `closed_folders` are not entered.
    An entry that went away while it was looked at is skipped. One that cannot be looked at for
    any other reason is a fault, since a survey that skipped it would report nothing where
    something may be. The one exception is a folder more than WALK_DEPTH below `top`, or one whose
    path is longer than the system takes: it is not looked into, and when the account owns it,
    it goes into `found.too_deep`, to be removed whole with everything in it."""
    user, group = account
    owned = set(found.owned)

    def may_write(entry_status: os.stat_result) -> bool:
        mode = entry_status.st_mode
        by_group = entry_status.st_gid == group and mode & stat.S_IWGRP
        return bool(mode & stat.S_IWOTH or by_group)

    def note(path: str, entry_status: os.stat_result) -> None:
        mode = entry_status.st_mode
        if entry_status.st_uid == user:
            found.owned.append(path)
            owned.add(path)
        elif stat.S_ISDIR(mode) and may_write(entry_status):
            found.writable_folders.append(path)
        elif stat.S_ISREG(mode) and may_write(entry_status):
            found.writable_files[path] = digest(path)

    def too_deep(folder: str) -> None:
        if folder not in owned:
            raise LeftBehind(f"{folder} is too deep to look into, and the account does not own it")
        found.too_deep.append(folder)

    try:
        note(top, os.stat(top))
    except OSError as error:
        raise LeftBehind(f"{top} cannot be looked at: {error}") from error
    pending = [(top, 0)]
    while pending:
        folder, depth = pending.pop()
        try:
            entries = list(os.scandir(folder))
        except GONE:
            continue
        except OSError as error:
            if error.errno == errno.ENAMETOOLONG:
                too_deep(folder)
                continue
            raise LeftBehind(f"{folder} cannot be looked into: {error}") from error
        for entry in entries:
            if entry.path in mount_points or is_under(entry.path, closed_folders):
                continue
            try:
                entry_status = entry.stat(follow_symlinks=False)
            except GONE:
                continue
            except OSError as error:
                if error.errno == errno.ENAMETOOLONG:
                    too_deep(folder)
                    break
                raise LeftBehind(f"{entry.path} cannot be looked at: {error}") from error
            note(entry.path, entry_status)
            if not stat.S_ISDIR(entry_status.st_mode):
                continue
            if depth + 1 > WALK_DEPTH:
                too_deep(entry.path)
            else:
                pending.append((entry.path, depth + 1))


def survey(account: Account, closed: Iterable[Path]) -> Survey:
    """Walk, as root, every mounted filesystem a file could be kept in: every mount that is not
    read-only, not one of the kernel's own views and not under a `closed` folder. Each is walked
    from its own mount point without crossing into another mount."""
    closed_folders = [str(folder) for folder in closed]
    found = Survey()
    every_mount = mounts()
    mount_points = {mount_point for mount_point, _, _ in every_mount}
    for mount_point, kind, options in every_mount:
        skipped = kind in KERNEL_MOUNTS or "ro" in options or is_under(mount_point, closed_folders)
        if skipped or not os.path.isdir(mount_point):
            continue
        walk(mount_point, account, found, mount_points, closed_folders)
    found.owned = sorted(set(found.owned))
    found.writable_folders = sorted(set(found.writable_folders))
    return found


def remove_owned(owned: list[str]) -> None:
    """Remove the entries of a survey's `owned`. Only the top of each tree of them is removed by
    name, the rest with it, so no path is longer than the top's. A folder goes with `rm -rf`, which
    walks a tree of any depth without recursion and without long paths (a recursive removal in
    Python stops at its recursion limit). What fails to go is found by the next survey."""
    every = set(owned)
    for path in owned:
        if os.path.dirname(path) in every:
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            subprocess.run(["rm", "-rf", "--", path], capture_output=True, check=False)
        else:
            try:
                os.unlink(path)
            except OSError:
                pass


def clear_files(
    account: Account,
    closed: Iterable[Path],
    before: Survey | None,
) -> tuple[Survey, int, list[str]]:
    """Remove everything the account owns, on every writable mount, and check that nothing of it
    is left and that no file it could write without owning it has changed since `before`. Returns
    the survey after the removal, to compare the next one with, how many entries were removed, and
    the folders of the account's that were too deep to walk (removed with the rest). Anything left
    or changed is a fault of the grade: the next session would not start from nothing. The folders
    the account can write get their times set back, which making a file in one moves."""
    closed_folders = list(closed)
    found = survey(account, closed_folders)
    removed = len(found.owned)
    too_deep = found.too_deep
    if found.owned:
        remove_owned(found.owned)
        found = survey(account, closed_folders)
    if found.owned:
        raise LeftBehind(f"files of the measured account could not be removed: {found.owned[:10]}")
    if before is not None:
        changed = [
            path
            for path, content in found.writable_files.items()
            if before.writable_files.get(path, content) != content
        ]
        if changed:
            raise LeftBehind(
                "a file the measured account can write, and does not own, changed during a "
                f"session, so what it holds could pass to the next: {changed[:10]}"
            )
    for folder in found.writable_folders:
        try:
            os.utime(folder, ns=(0, 0))
        except OSError as error:
            raise LeftBehind(f"the times of {folder} could not be set back: {error}") from error
    return found, removed, too_deep


def used_bytes(mount: str) -> int:
    """The bytes in use on a mounted filesystem, as the filesystem counts them: every file on it,
    whoever owns it, with a name or without one (a file unlinked while a process holds it open)."""
    usage = os.statvfs(mount)
    return (usage.f_blocks - usage.f_bfree) * usage.f_frsize


def file_mounts(folders: Iterable[str]) -> list[str]:
    """The mounted filesystems the given folders are on, each once."""
    by_device: dict[int, str] = {}
    for folder in folders:
        by_device.setdefault(os.stat(folder).st_dev, folder)
    return sorted(by_device.values())


def tree_bytes(folder: str) -> int:
    """The bytes of the regular files under a folder, each file once. Entries that go away while
    they are looked at are skipped."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for parent, _, names in os.walk(folder):
        for name in names:
            try:
                entry = os.lstat(os.path.join(parent, name))
            except GONE:
                continue
            key = (entry.st_dev, entry.st_ino)
            if stat.S_ISREG(entry.st_mode) and key not in seen:
                seen.add(key)
                total += entry.st_size
    return total


class HeldFiles:
    """The bytes a session holds in files, read on a thread of its own every `interval_s`.

    Under a grade (`by_filesystem`), it is how far the bytes in use on the filesystems the
    measured process can write have risen above their level when the session started. It counts
    by filesystem and not by owner or by name, because root cannot look at another account's open
    files in a grading container (/proc/<pid>/fd is closed to it), so a file without a name could
    not be counted any other way. What the grader itself writes there during a session (the
    measured process's output) is counted with it. A memory file that is on no filesystem
    (memfd_create) cannot be seen at all, which is why the runner refuses that call.

    Where the library runs under the account of whoever measures it, the filesystems hold that
    person's other work too, so there it is the bytes of the files under the session's work
    folder (the library's home and temporary folder) and nothing else.

    `bytes()` is the latest reading. A reading that fails is kept and raised by `bytes()`: a
    figure that silently read as zero would let memory hide in a file."""

    def __init__(self, folders: Iterable[str], by_filesystem: bool, interval_s: float = 0.05):
        self.folders = list(folders)
        self.by_filesystem = by_filesystem
        self.mounts = file_mounts(self.folders) if by_filesystem else []
        self.interval_s = interval_s
        self._start = {mount: used_bytes(mount) for mount in self.mounts}
        self._latest = 0
        self._failure: OSError | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._latest = self.read()
            except OSError as error:
                self._failure = error
                return
            time.sleep(self.interval_s)

    def read(self) -> int:
        """The bytes held now. By filesystem, a mount that holds less than at the start counts
        0."""
        if not self.by_filesystem:
            return sum(tree_bytes(folder) for folder in self.folders)
        return sum(max(0, used_bytes(mount) - self._start[mount]) for mount in self.mounts)

    def bytes(self) -> int:
        if self._failure is not None:
            raise MeasuringFault(
                f"the bytes held in files could not be read: {self._failure}"
            ) from self._failure
        return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
