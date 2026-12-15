"""Running a dbscan-torch library in a separate process, the way a grade does (sandbox_child.py is
the child). The library is imported only in the child, and the parent holds the clock: a call's time
runs from sending its command to reading the child's answer, and the labels are read at that moment.
The parent also compares the labels of repeated calls itself, so the child's word decides nothing
that can be checked from outside.

Run as root (a grade), the child runs as `nobody`, in its own PID namespace where the host allows
it, with a private working directory as HOME and TMPDIR. Run as an ordinary user (on the agent's
machine), the child runs as that user. Each child has its own process group, which is killed when a
call goes over its limit. Whenever a child stops (between families, after a failed call, after the
call in a new process, at the end), the whole account is ended (end_account): a kill sent as
`nobody` to every process it may signal, repeated until a listing finds none, so nothing the
library started outlives its child. The sender of that kill is the account's own while it sends,
so something the library left running could stop it: it is waited for a second at most and then
killed by root, and when its kill did not go out root kills each listed process itself. Something
still there after ACCOUNT_END_SECONDS is a fault of the grading machine (AccountNotEnded), and
the grade stops without a reward. Once no process of the account is left, what it owns in the
folders every account may write (/tmp, /var/tmp, /run/lock, /dev/shm) is removed at any depth,
without following a link (remove_account_files), so nothing it wrote there passes to the next step
either. Something of it that cannot be removed is the same fault.

As root the GPU's device files are open to `nobody` only while a child on CUDA runs, and while a
grade installs the library (show_gpu). A child that measures the CPU starts with
CUDA_VISIBLE_DEVICES empty and the files closed, and since the account was ended when the files
were last closed, no process of it still holds one open. So a CPU time is never a GPU's. The
points of a timed call are written to a file the child cannot read until the clock starts.

A child has two folders (make_child_folders). The outer one only this process can write: the
points go there, and the child's stderr, which this process reads back by name. The inner one,
`home`, is the child's own: its HOME and TMPDIR, where it writes its labels. Run as root, the outer
folder has to be made where `nobody` cannot write, or the library could put a folder of its own in
its place. So nothing this process reads by name sits where the library could put a link to a file
of the grader's, and a labels file that is a link is not read.

MemorySampler samples from outside, every 0.1 s on the CPU and every 0.01 s on CUDA. On the CPU, as
root, it is the resident memory of every process the account has, so work moved out of the child's
process group is counted (as an ordinary user it is the child's process group), plus what was added
to /dev/shm since the child was watched, which is memory that no process holds resident. A process whose first thread has ended while
another runs reads no memory of its own, so it is read through a running thread of it
(MemoryReader), and a sample that cannot read every process is not a valid sample: it is counted
as missed and adds nothing to the peak. On CUDA it is the device's used memory as NVML
reports it (read with ctypes, about 9 microseconds a reading; nvidia-smi only when NVML cannot be
loaded), less what was in use before the child started (so the CUDA context is included). Host
memory, pinned or not, is not part of the CUDA figure.
Per-process GPU numbers are not used: in a container with its own PID namespace nvidia-smi lists
the host's process ids, which never match the child's.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

CHILD = Path(__file__).resolve().parent / "sandbox_child.py"
PROTOCOL_PREFIX = b"HFP "
SAMPLE_INTERVAL_SECONDS = 0.1
# A CUDA reading is one NVML call, so the GPU is sampled ten times as often. The CPU's reading can
# spend THREAD_SEARCH_SECONDS looking for threads, so it keeps the longer interval.
CUDA_SAMPLE_INTERVAL_SECONDS = 0.01
SHARED_MEMORY = Path("/dev/shm")
# Variables a child never sees: the run's own settings and credentials.
HIDDEN_PREFIXES = ("ARX_", "MODAL_", "HF_TOKEN", "AWS_")
# The most this process reads of a file the child wrote: the labels of 10,000,000 points are 40 MB.
MOST_CHILD_BYTES = 1 << 28
# How long the kill sent as the library's account is waited for before root kills its sender.
SIGNAL_WAIT_SECONDS = 1.0
# How long ending the account may take in all. A killed process is not gone at once, least of all
# one with many threads on a busy machine, so it is given this long before anything is a fault.
ACCOUNT_END_SECONDS = 60.0
# The folders every account may write in, cleared of what the library's account owns whenever the
# account is ended.
CLEARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock", "/dev/shm")
# The process and thread folders the memory and the account are read from.
PROC = Path("/proc")
# The highest process number when the system does not say (the Linux default on 64 bits).
DEFAULT_PID_MAX = 4_194_304
# How long one sample may spend looking for a running thread of a process whose first thread has
# ended. A search that runs out goes on from where it stopped at the next sample.
THREAD_SEARCH_SECONDS = 0.05


@dataclass
class CallResult:
    """One call or timed window. status: ok, over_limit (killed at its limit), raised (the library
    raised an exception, see error_type) or died (the process exited or answered wrongly)."""

    status: str
    labels: np.ndarray | None = None
    seconds: float = 0.0
    error_type: str = ""
    error_message: str = ""
    device: str = ""
    dtype: str = ""
    repeats_equal: bool = True
    threads_equal: bool = True
    log_tail: str = ""


@cache
def child_prefix() -> tuple[str, ...]:
    """The wrapper a child starts under: as root, a PID namespace where the host allows one and
    `nobody`'s user and group, and nothing otherwise."""
    if os.geteuid() != 0:
        return ()
    prefix: tuple[str, ...] = ()
    if shutil.which("unshare"):
        probe = subprocess.run(
            ["unshare", "--pid", "--fork", "--kill-child", "true"], capture_output=True
        )
        if probe.returncode == 0:
            prefix += ("unshare", "--pid", "--fork", "--kill-child")
    if shutil.which("setpriv"):
        drop = ("setpriv", "--reuid=nobody", "--regid=nogroup", "--clear-groups")
        probe = subprocess.run([*prefix, *drop, "true"], capture_output=True)
        if probe.returncode == 0:
            prefix += drop
    return prefix


def child_environment(work: Path, device: str = "cuda") -> dict[str, str]:
    """The environment a child starts with. A child that measures the CPU sees no GPU."""
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith(HIDDEN_PREFIXES)
    }
    environment.update(
        HOME=str(work),
        TMPDIR=str(work),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONSAFEPATH="1",
    )
    environment.pop("PYTHONPATH", None)
    if device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    return environment


def show_gpu(device: str) -> None:
    """As root, open the GPU's device files to every account for a child on CUDA and close them
    to all but root otherwise. The library can set CUDA_VISIBLE_DEVICES back, but as `nobody` it
    cannot open a closed device file. A mode does not take back a file that is already open, so
    the files are closed together with ending the account (Session.stop, run_once). Does nothing
    as an ordinary user, who cannot change the files."""
    if os.geteuid() != 0:
        return
    mode = 0o666 if device == "cuda" else 0o600
    for path in Path("/dev").glob("nvidia*"):
        if path.is_char_device():
            path.chmod(mode)


def make_child_folders(prefix: str, root: str | None = None) -> tuple[Path, Path]:
    """The two folders of a child, made under `root`: the outer one, which the child can read and
    only this process can write (points and the child's stderr), and `home` inside it, which the
    child can write (its HOME, TMPDIR and labels). Under a `root` the library cannot write, it
    can neither swap the outer folder nor anything in it."""
    closed = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    closed.chmod(0o755)
    home = closed / "home"
    home.mkdir()
    home.chmod(0o777)
    return closed, home


def log_tail(path: Path, limit: int = 2000) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode("utf-8", "replace").strip()


def read_child_file(path: Path) -> bytes | None:
    """The bytes of a file the child wrote in its own folder, removed once read, or None when
    there is no such regular file. The library can write that folder, so a link is not followed
    (it could name a file only this process may read), a pipe is not waited on and no more than
    MOST_CHILD_BYTES are read."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        return None
    with os.fdopen(descriptor, "rb") as file:
        data = file.read(MOST_CHILD_BYTES)
    path.unlink(missing_ok=True)
    return data


def read_labels(path: Path) -> np.ndarray | None:
    """A labels file the child wrote, removed once read, or None when it is not there."""
    data = read_child_file(path)
    if data is None:
        return None
    whole = len(data) - len(data) % np.dtype(np.int32).itemsize
    return np.frombuffer(data[:whole], dtype=np.int32)


def read_error(path: Path) -> tuple[str, str] | None:
    """The exception type and message the child wrote, or None when the file is not readable."""
    data = read_child_file(path)
    try:
        error = json.loads(data.decode("utf-8", "replace")) if data is not None else None
        return str(error["error_type"]), str(error["error_message"])
    except (ValueError, KeyError, TypeError):
        return None


def kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


@cache
def nobody_account() -> tuple[int, int] | None:
    """The uid and gid of `nobody`, or None when there is none (so there is no account to end)."""
    try:
        import pwd

        entry = pwd.getpwnam("nobody")
    except (ImportError, KeyError):
        return None
    return entry.pw_uid, entry.pw_gid


@cache
def account_prefix() -> tuple[str, ...]:
    """`nobody`'s user and group with no extra groups, and nothing as an ordinary user. Unlike
    child_prefix this makes no PID namespace, so what runs under it sees the whole account."""
    if os.geteuid() != 0:
        return ()
    if shutil.which("setpriv"):
        drop = ("setpriv", "--reuid=nobody", "--regid=nogroup", "--clear-groups")
        if subprocess.run([*drop, "true"], capture_output=True).returncode == 0:
            return drop
    return ()


def status_fields(number: int | str) -> dict[str, str] | None:
    """The fields of /proc/<number>/status, or None when no process or thread has the number. The
    status of a thread is readable under its own number though no listing of /proc shows it."""
    try:
        status = (PROC / str(number) / "status").read_text()
    except OSError:
        return None
    return dict(line.split(":", 1) for line in status.splitlines() if ":" in line)


def first_number(fields: dict[str, str], name: str) -> int:
    """The number a status field starts with (the kB of VmRSS, the count of Threads), or 0."""
    words = fields.get(name, "").split()
    return int(words[0]) if words and words[0].isdigit() else 0


def runs_as_account(pid: int) -> bool:
    """Whether one process is the library's account's and still runs. A process is the account's
    by the ids in its status as well as by the uid its /proc entry belongs to, which a process
    hands to root by making itself undumpable. One that has ended and waits to be collected (a
    zombie) does not count, unless its status counts more than one thread: that is how a grading
    container lists a process whose first thread has ended while another still runs."""
    account = nobody_account()
    fields = status_fields(pid)
    if account is None or fields is None:
        return False
    try:
        owner = (PROC / str(pid)).stat().st_uid
    except OSError:
        return False
    owners = {owner, *(int(word) for word in fields.get("Uid", "").split() if word.isdigit())}
    if account[0] not in owners:
        return False
    return not has_ended(fields) or first_number(fields, "Threads") > 1


def has_ended(fields: dict[str, str]) -> bool:
    """Whether a status says its process or thread has ended (a zombie, or dead)."""
    return fields.get("State", "").strip()[:1] in ("Z", "X")


def is_half_ended(fields: dict[str, str]) -> bool:
    """Whether a status is that of a process whose first thread has ended while another runs: it
    is listed as ended, with no memory of its own, and more than one thread."""
    return has_ended(fields) and first_number(fields, "Threads") > 1


def account_processes() -> list[int]:
    """Every process the library's account has that still runs (none as an ordinary user)."""
    if os.geteuid() != 0 or nobody_account() is None:
        return []
    numbers = [int(entry) for entry in os.listdir(PROC) if entry.isdigit()]
    return [pid for pid in numbers if runs_as_account(pid)]


class AccountNotEnded(RuntimeError):
    """Processes of the library's account were still there after being killed over and over, or
    files of it could not be removed from the cleared folders: a fault of the grading machine,
    never of the library, so the grade stops without a reward."""


# Senders of the account's kill that root killed and has not collected yet (senders_left).
killed_senders: list[int] = []


def signal_account() -> bool:
    """Send SIGKILL, as the library's account, to every process that account may signal: all of
    its own in one call, whatever session or group they moved to, and nothing else. True when
    the kill went out.

    The sender is a process of the account's for as long as it takes, so a process the library
    left running can stop it before it has sent anything. It is waited for no longer than
    SIGNAL_WAIT_SECONDS and then killed by root, which nothing of the account's can prevent, so
    the library cannot hold a grade here. A sender root killed is kept until it has ended
    (senders_left)."""
    uid, gid = nobody_account()
    child = os.fork()
    if child == 0:
        code = 1
        try:
            os.setgroups([])
            os.setgid(gid)
            os.setuid(uid)
            try:
                os.kill(-1, signal.SIGKILL)
            except ProcessLookupError:
                pass  # nothing of the account's is left to signal
            code = 0
        finally:
            os._exit(code)

    until = time.monotonic() + SIGNAL_WAIT_SECONDS
    while time.monotonic() < until:
        collected, status = os.waitpid(child, os.WNOHANG)
        if collected:
            return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        time.sleep(0.002)
    os.kill(child, signal.SIGKILL)
    killed_senders.append(child)
    return False


def senders_left() -> int:
    """Collect the senders root killed that have ended, without waiting, and say how many have
    not. One that is not gone yet is not known to be past sending, so the account is not ended
    while one is left."""
    still_there = []
    for child in killed_senders:
        try:
            collected, _ = os.waitpid(child, os.WNOHANG)
        except ChildProcessError:
            continue
        if not collected:
            still_there.append(child)
    killed_senders[:] = still_there
    return len(killed_senders)


def kill_listed() -> None:
    """Send SIGKILL as root to each process a listing shows for the library's account. A process
    number can pass to another process between the listing and the kill, so each one's account
    is looked at again just before its kill is sent."""
    for pid in account_processes():
        if runs_as_account(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue


def end_account(seconds: float = ACCOUNT_END_SECONDS) -> list[int]:
    """As root, kill every process of the library's account and do not return while one is left,
    for up to `seconds`. Returns what is still there then (nothing when the account is clean).

    There are two kills, because each has a gap the other closes. The kill sent as the account
    (signal_account) reaches everything the account may signal in one call, before anything is
    listed, so nothing slips between a listing and a kill however fast it starts new processes.
    But its sender is the account's own while it sends, and a process the library left running
    can stop the sender first. When that kill did not go out, root sends one itself to each
    process a listing shows (kill_listed), which nothing of the account's can stop. Both are
    sent again until a listing finds nothing and every sender has ended: a killed process can
    have started another, and one with many threads is listed for as long as they take to end."""
    if os.geteuid() != 0 or nobody_account() is None:
        return []
    deadline = time.monotonic() + seconds
    while True:
        if not signal_account():
            kill_listed()
        if not senders_left() and not account_processes():
            return []
        if time.monotonic() > deadline:
            return sorted({*account_processes(), *killed_senders})
        time.sleep(0.05)


def account_entries(uid: int) -> list[str]:
    """What the account owns in the cleared folders, at any depth, each tree of it by its top entry
    alone. Nothing is reached through a link: every entry is looked at with lstat, and only a
    folder that is not the account's is looked into."""
    found = []
    pending = [
        folder
        for folder in CLEARED_FOLDERS
        if os.path.isdir(folder) and not os.path.islink(folder)
    ]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                status = entry.stat(follow_symlinks=False)
                if status.st_uid == uid:
                    found.append(entry.path)
                elif stat.S_ISDIR(status.st_mode):
                    pending.append(entry.path)
    return found


def remove_account_files(when: str) -> None:
    """As root, remove what the library's account owns in the cleared folders, once no process of
    it is left. A tree of the account's goes whole with `rm -rf`, which walks any depth and removes
    a link itself, never what it points at. Anything of the account's still there afterwards raises
    AccountNotEnded."""
    account = nobody_account()
    if os.geteuid() != 0 or account is None:
        return
    for path in account_entries(account[0]):
        subprocess.run(["rm", "-rf", "--", path], capture_output=True, check=False)

    left = account_entries(account[0])
    if left:
        raise AccountNotEnded(
            f"{len(left)} files of the library's account could not be removed {when}"
        )


def require_account_ended(when: str) -> None:
    """End the library's account, then remove what it owns in the cleared folders, and raise
    AccountNotEnded when something of it is left."""
    survivors = end_account()
    if survivors:
        raise AccountNotEnded(
            f"{len(survivors)} processes of the library's account were left {when}"
        )
    remove_account_files(when)


def highest_number() -> int:
    """The highest number a process or thread can have (pid_max)."""
    try:
        return int((PROC / "sys" / "kernel" / "pid_max").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return DEFAULT_PID_MAX


class MemoryReader:
    """The resident memory of a set of processes, read from their status files, for MemorySampler.

    A process whose first thread has ended while another runs reads no memory of its own. Its
    memory is read from the status of a thread of it that still runs, whose VmRSS is the whole
    process's: from its task folder when it has one, else from the thread found for it before,
    else by a search of every number up to pid_max for a running thread whose Tgid is the
    process. A search over a window of numbers could be dodged by a program that starts threads
    until one falls outside it, so the search covers every number. It has THREAD_SEARCH_SECONDS
    in each sample and goes on from where it stopped in the next. A process whose memory could
    not be read is never counted as 0: `read` says how many there were."""

    def __init__(self, budget: float = THREAD_SEARCH_SECONDS) -> None:
        self.budget = budget
        self.highest = highest_number()
        # A process whose first thread has ended -> the number of a running thread of it.
        self.thread_of: dict[int, int] = {}
        # The processes the search is looking for a thread of.
        self.sought: set[int] = set()
        self.position = 1  # the number the search tries next

    def read(self, pids: list[int]) -> tuple[int, int]:
        """The resident bytes of the processes `pids` and how many of them could not be read. A
        process that is gone by the time it is read holds nothing and is left out."""
        began = time.monotonic()
        held = 0
        unread: set[int] = set()
        for pid in pids:
            fields = status_fields(pid)
            if fields is None:
                continue
            if not is_half_ended(fields):
                held += first_number(fields, "VmRSS") * 1024
                continue
            through_thread = self.from_task_folder(pid)
            if through_thread is None:
                through_thread = self.from_known_thread(pid)
            if through_thread is None:
                unread.add(pid)
            else:
                held += through_thread
        held += self.search(unread, began + self.budget)
        return held, len(unread)

    def thread_memory(self, pid: int, number: int) -> int | None:
        """The bytes a thread of `pid` numbered `number` reports for the process, or None when the
        number is not a running thread of that process."""
        fields = status_fields(number)
        if fields is None or fields.get("Tgid", "").strip() != str(pid) or has_ended(fields):
            return None
        return first_number(fields, "VmRSS") * 1024

    def from_task_folder(self, pid: int) -> int | None:
        """The process's memory through a running thread its task folder lists, or None when it
        has no task folder or the folder lists none."""
        try:
            names = os.listdir(PROC / str(pid) / "task")
        except OSError:
            return None
        for name in names:
            if not name.isdigit() or int(name) == pid:
                continue
            held = self.thread_memory(pid, int(name))
            if held is not None:
                self.thread_of[pid] = int(name)
                return held
        return None

    def from_known_thread(self, pid: int) -> int | None:
        """The process's memory through the thread found for it before, if that still runs."""
        number = self.thread_of.get(pid)
        held = None if number is None else self.thread_memory(pid, number)
        if held is None:
            self.thread_of.pop(pid, None)
        return held

    def search(self, unread: set[int], deadline: float) -> int:
        """Look for a running thread of every process in `unread` at once, trying the numbers one
        after another from where the last search stopped (or from just after the lowest of them
        when none was being looked for). Stops when each is found or at the deadline, and leaves
        in `unread` the ones still to look for. Returns the memory of the ones found."""
        self.sought &= unread
        if not unread:
            return 0
        if not self.sought:
            self.position = min(unread) % self.highest + 1
        self.sought |= unread
        by_name = {str(pid): pid for pid in unread}
        held = 0
        while unread and time.monotonic() < deadline:
            fields = status_fields(self.position)
            if fields is not None and not has_ended(fields):
                pid = by_name.get(fields.get("Tgid", "").strip())
                if pid in unread and pid != self.position:
                    self.thread_of[pid] = self.position
                    held += first_number(fields, "VmRSS") * 1024
                    unread.discard(pid)
                    self.sought.discard(pid)
            self.position = self.position % self.highest + 1
        return held


class ProtocolReader:
    """Reads the child's protocol lines with a deadline, skipping anything else it prints. Returns
    the line without its prefix, None at the deadline, or "" when the child closed its output."""

    def __init__(self, stream) -> None:
        self.descriptor = stream.fileno()
        self.buffer = b""

    def next_line(self, deadline: float) -> str | None:
        while True:
            end = self.buffer.find(b"\n")
            if end >= 0:
                line, self.buffer = self.buffer[:end], self.buffer[end + 1 :]
                if line.startswith(PROTOCOL_PREFIX):
                    return line[len(PROTOCOL_PREFIX) :].decode("utf-8", "replace").strip()
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self.descriptor], [], [], min(remaining, 1.0))
            if not ready:
                continue
            chunk = os.read(self.descriptor, 65536)
            if not chunk:
                return ""
            self.buffer += chunk


@dataclass
class Session:
    """One long-lived child serving many calls on one device. A call that goes over its limit or
    kills the process ends the child, and the next call starts a new one (within `start_limit`)."""

    python: str
    device: str
    start_limit: float = 180.0
    work_root: str | None = None
    process: subprocess.Popen | None = field(default=None, init=False)
    process_group: int | None = field(default=None, init=False)
    reader: ProtocolReader | None = field(default=None, init=False)
    work: Path | None = field(default=None, init=False)
    closed: Path | None = field(default=None, init=False)
    stderr: object = field(default=None, init=False)
    counter: int = field(default=0, init=False)

    @property
    def group(self) -> int | None:
        """The running child's process group, which the memory sampler watches."""
        if self.process is None or self.process.poll() is not None:
            return None
        return self.process_group

    def start(self) -> CallResult | None:
        """Start the child if it is not running: None when it is ready, else why it is not."""
        if self.process is not None and self.process.poll() is None:
            return None
        if self.work is None:
            self.closed, self.work = make_child_folders("dbscan_session_", self.work_root)
            self.stderr = open(self.closed / "stderr.log", "ab")  # noqa: SIM115  closed in close()
        command = [
            *child_prefix(),
            self.python,
            str(CHILD),
            "--session",
            str(self.work / "labels"),
            "--device",
            self.device,
        ]
        show_gpu(self.device)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            env=child_environment(self.work, self.device),
            cwd=str(self.work),
            start_new_session=True,
        )
        self.process_group = os.getpgid(self.process.pid)
        self.reader = ProtocolReader(self.process.stdout)
        line = self.reader.next_line(time.monotonic() + self.start_limit)
        if line == "READY":
            return None
        status = "over_limit" if line is None else "died"
        self.stop()
        return CallResult(
            status,
            error_message=f"the library's process did not start within {self.start_limit:.0f} s"
            if status == "over_limit"
            else "the library's process exited before it was ready",
            log_tail=log_tail(self.closed / "stderr.log"),
        )

    def stop(self) -> None:
        """Stop the child, close the GPU's device files to the account and end the account, so
        nothing the library started outlives its child or keeps a device file open."""
        if self.process is not None:
            kill_group(self.process)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self.process = None
            self.process_group = None
            self.reader = None
        show_gpu("cpu")
        require_account_ended("after a child was stopped")

    def write_points(self, points: np.ndarray, name: str) -> Path:
        """Write the points of a command to a file only this process can read. `send` opens it to
        the child as the clock starts, so the library cannot read a cloud ahead of its call."""
        points = np.ascontiguousarray(points, dtype=np.float32)
        path = self.closed / name
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as file:
            points.tofile(file)
        return path

    def send(self, command: str, points: Path, limit: float) -> tuple[str | None, float]:
        """Open the points file to the child, send one command and read the answer: (the line or
        None at the limit, seconds)."""
        started = time.monotonic()
        points.chmod(0o644)
        try:
            self.process.stdin.write(command.encode())
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            return "", time.monotonic() - started
        line = self.reader.next_line(started + limit)
        return line, time.monotonic() - started

    def failed(self, line: str | None, seconds: float, what: str) -> CallResult:
        """The child went over its limit (None) or answered wrongly: it is stopped either way."""
        tail = log_tail(self.closed / "stderr.log")
        self.stop()
        if line is None:
            return CallResult(
                "over_limit", seconds=seconds, error_message=f"{what} went over its limit"
            )
        return CallResult(
            "died",
            seconds=seconds,
            error_message=f"the library's process died during {what}",
            log_tail=tail,
        )

    def evaluate(
        self,
        points: np.ndarray,
        eps: float,
        min_samples: int,
        *,
        limit: float,
        repeats: int = 1,
        threads: tuple[int, ...] = (),
    ) -> CallResult:
        """One call with its determinism calls (EVAL), not timed for speed: `repeats` calls in all
        and one more at each thread count, all on the same points. The labels of every call are
        compared here, so `repeats_equal` and `threads_equal` do not rest on the child's word."""
        problem = self.start()
        if problem is not None:
            return problem
        identifier = self.counter
        self.counter += 1
        path = self.write_points(points, f"points_{identifier}.bin")
        n = points.shape[0]
        columns = points.shape[1] if points.ndim == 2 else 2
        thread_list = ",".join(str(count) for count in threads) or "-"
        command = (
            f"EVAL {identifier} {path} {n} {columns} {float(eps)!r} {min_samples} {repeats} "
            f"{thread_list}\n"
        )
        line, seconds = self.send(command, path, limit)
        path.unlink(missing_ok=True)
        labels_path = self.work / f"labels.{identifier}"
        calls = max(1, repeats) + len(threads)
        every_call = [read_labels(Path(f"{labels_path}.{call}")) for call in range(calls)]
        parts = (line or "").split()
        if len(parts) < 3 or parts[:2] != ["DONE", str(identifier)]:
            return self.failed(line, seconds, "a call")
        if parts[2] == "ERR":
            error = read_error(Path(f"{labels_path}.err"))
            if error is None:
                return self.failed("", seconds, "a call")
            return CallResult(
                "raised", seconds=seconds, error_type=error[0], error_message=error[1]
            )
        if any(labels is None for labels in every_call):
            return self.failed("", seconds, "a call")
        first = every_call[0]
        repeated = every_call[1 : max(1, repeats)]
        threaded = every_call[max(1, repeats) :]
        return CallResult(
            "ok",
            labels=first,
            seconds=seconds,
            device=parts[3] if len(parts) > 3 else "",
            dtype=parts[4] if len(parts) > 4 else "",
            repeats_equal=all(np.array_equal(labels, first) for labels in repeated),
            threads_equal=all(np.array_equal(labels, first) for labels in threaded),
        )

    def time_window(
        self, clouds: np.ndarray, eps: float, min_samples: int, *, limit: float
    ) -> CallResult:
        """One call on each cloud of `clouds` (shape (calls, n, 2)), one after another (TIME, one
        cloud each), each clocked from sending its command to reading the answer. Each call's
        cloud is in a file of its own that the library's account cannot read (0600, root's) until
        `send` opens it for that call, and the call's labels are read and taken away before the
        next file is opened. So the later clouds of a window are out of the library's reach while
        it answers the one in front of it, and it cannot change an answer it has given. The
        window's time is the sum of the per-call round trips (what this process does between two
        calls is not in it), and its labels are the calls' labels one after another. The limit is
        on the window as a whole, by the wall clock. A raised exception ends the child, so it
        counts as died."""
        problem = self.start()
        if problem is not None:
            return problem
        identifier = self.counter
        self.counter += 1
        calls, n, columns = clouds.shape
        paths = [
            self.write_points(clouds[call], f"timed_{identifier}_{call}.bin")
            for call in range(calls)
        ]
        deadline = time.monotonic() + limit
        collected: list[np.ndarray] = []
        window_seconds = 0.0
        try:
            for call, path in enumerate(paths):
                remaining = deadline - time.monotonic()
                tag = f"{identifier}_{call}"
                command = f"TIME {tag} {path} {n} {columns} {float(eps)!r} {min_samples}\n"
                line, seconds = self.send(command, path, max(0.0, remaining))
                window_seconds += seconds
                path.unlink(missing_ok=True)
                labels = read_labels(self.work / f"labels.{tag}") if line == f"DONE {tag}" else None
                if labels is None:
                    answer = line if line != f"DONE {tag}" else ""
                    return self.failed(answer, window_seconds, f"a timed window of {calls} calls")
                collected.append(labels)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)
        labels = np.concatenate(collected) if calls > 1 else collected[0]
        return CallResult("ok", labels=labels, seconds=window_seconds)

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.write(b"EXIT\n")
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                pass
        self.stop()
        if self.stderr is not None:
            self.stderr.close()
            self.stderr = None
        if self.closed is not None:
            shutil.rmtree(self.closed, ignore_errors=True)
            self.work = None
            self.closed = None


def run_once(
    python: str,
    device: str,
    points: np.ndarray,
    eps: float,
    min_samples: int,
    *,
    limit: float,
    work_root: str | None = None,
) -> CallResult:
    """One call in a fresh process (starting the interpreter and importing the library included),
    for the check that labels are the same across processes. The account is ended afterwards,
    the session's idle child with it, which the next family starts again."""
    closed, work = make_child_folders("dbscan_once_", work_root)
    points = np.ascontiguousarray(points, dtype=np.float32)
    points_path = closed / "points.bin"
    points.tofile(points_path)
    points_path.chmod(0o644)
    labels_path = work / "labels.bin"
    command = [
        *child_prefix(),
        python,
        str(CHILD),
        "--once",
        str(points_path),
        str(points.shape[0]),
        repr(float(eps)),
        str(min_samples),
        str(labels_path),
        "--device",
        device,
    ]
    show_gpu(device)
    started = time.monotonic()
    with open(closed / "stderr.log", "wb") as stderr:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=stderr,
            env=child_environment(work, device),
            cwd=str(work),
            start_new_session=True,
        )
        line = ProtocolReader(process.stdout).next_line(started + limit)
        seconds = time.monotonic() - started
        kill_group(process)
        process.wait()
    try:
        if line is None:
            return CallResult(
                "over_limit", seconds=seconds, error_message="the call went over its limit"
            )
        error = read_error(Path(f"{labels_path}.err")) if line == "ERR" else None
        if error is not None:
            return CallResult(
                "raised", seconds=seconds, error_type=error[0], error_message=error[1]
            )
        labels = read_labels(labels_path) if line == "DONE" else None
        if labels is None:
            return CallResult(
                "died",
                seconds=seconds,
                error_message="the library's process died",
                log_tail=log_tail(closed / "stderr.log"),
            )
        return CallResult("ok", labels=labels, seconds=seconds)
    finally:
        shutil.rmtree(closed, ignore_errors=True)
        show_gpu("cpu")
        require_account_ended("after the call in a new process")


def shared_memory_bytes() -> int:
    """The bytes held in SHARED_MEMORY, which are memory although no process has them resident:
    one call to the file system, so a library cannot slow the sampling down with many files."""
    try:
        details = os.statvfs(SHARED_MEMORY)
    except OSError:
        return 0
    return (details.f_blocks - details.f_bfree) * details.f_frsize


def nvml_memory_info():
    """An empty nvmlMemory_t."""
    import ctypes

    class MemoryInfo(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    return MemoryInfo()


@cache
def nvml_device():
    """NVML and the handle of device 0 (the device nvidia-smi lists first), or None when NVML
    cannot be loaded here."""
    import ctypes

    try:
        library = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    handle = ctypes.c_void_p()
    if library.nvmlInit_v2() != 0 or library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
        return None
    return library, handle


class MemorySampler:
    """The peak memory since the last reset, sampled from outside while a child is watched. What
    is counted depends on the device and the account (see `method` and the module docstring)."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.peak = 0.0
        self.resets = 0
        # Samples since the last reset that read every process, and samples that missed one.
        self.whole = 0
        self.missed = 0
        self.reader = MemoryReader()
        self.group: int | None = None
        # One sample at a time: the sampler's own thread and the measuring code both take them.
        self.sampling = threading.Lock()
        self.cuda_baseline = 0.0 if device == "cpu" else self.cuda_used()
        self.shm_baseline = 0
        self.interval = SAMPLE_INTERVAL_SECONDS if device == "cpu" else CUDA_SAMPLE_INTERVAL_SECONDS
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    @property
    def method(self) -> str:
        if self.device != "cpu":
            return "GPU memory of the device, less what was in use before the library started"
        if os.geteuid() == 0:
            return "resident memory of the library's account, plus what it added to /dev/shm"
        return "resident memory of the process group, plus what it added to /dev/shm"

    @staticmethod
    def cuda_used() -> float:
        """Bytes of memory in use on the GPU, from NVML, else from nvidia-smi."""
        import ctypes

        device = nvml_device()
        if device is not None:
            library, handle = device
            info = nvml_memory_info()
            if library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)) == 0:
                return float(info.used)
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        try:
            return float(result.stdout.strip().splitlines()[0]) * (1 << 20)
        except (ValueError, IndexError):
            return 0.0

    @staticmethod
    def group_pids(group: int) -> set[int]:
        import psutil

        pids = set()
        for process in psutil.process_iter(["pid"]):
            try:
                if os.getpgid(process.pid) == group:
                    pids.add(process.pid)
            except (ProcessLookupError, PermissionError, psutil.Error):
                continue
        return pids

    def sample(self) -> None:
        """Take one reading. A reading that could not read every process is counted as missed and
        adds nothing to the peak, and a reading begun before a reset is dropped, so memory from
        before the reset (the last axis's) never shows after it."""
        with self.sampling:
            with self.lock:
                group = self.group
                resets = self.resets
            if group is None:
                return
            unread = 0
            if self.device != "cpu":
                value = max(0.0, self.cuda_used() - self.cuda_baseline)
            else:
                # As root every process of the library's account, so work it moved to another
                # group is counted, and otherwise the child's process group.
                pids = account_processes() if os.geteuid() == 0 else sorted(self.group_pids(group))
                if not pids:
                    return
                value, unread = self.reader.read(pids)
                value += max(0, shared_memory_bytes() - self.shm_baseline)
            with self.lock:
                if resets != self.resets:
                    return
                if unread:
                    self.missed += 1
                else:
                    self.whole += 1
                    self.peak = max(self.peak, value)

    def readings(self) -> tuple[int, int]:
        """Since the last reset: the samples that read every process, and those that missed one."""
        with self.lock:
            return self.whole, self.missed

    def run(self) -> None:
        while not self.stopped.wait(self.interval):
            self.sample()

    def watch(self, group: int | None) -> None:
        held = shared_memory_bytes()
        with self.lock:
            self.group = group
            self.shm_baseline = held

    def reset(self) -> None:
        with self.lock:
            self.peak = 0.0
            self.whole = 0
            self.missed = 0
            self.resets += 1

    def close(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=2)
