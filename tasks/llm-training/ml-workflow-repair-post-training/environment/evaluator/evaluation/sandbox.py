"""A model's program, run in the judge so that nothing it does can decide its own verdict.

Some benchmarks score a reply by running the program in it. The judge runs as root in the agent's container once the
agent has stopped, so a program run carelessly there can end before its tests with exit status 0, write the verdict
file its scorer reads, rewrite the expected output, leave a process behind that does either for the next item, or
take the judge down with a loop, a fork bomb or a memory bomb. A scorer that runs a reply's code uses this module.

    from evaluation import sandbox
    mark = sandbox.token()                 # drawn fresh for every run, printed after the last test
    result = sandbox.run(["python3", "main.py"], files={"main.py": reply + tests + f"\\nprint({mark!r})\\n"},
                         timeout=10, memory_mb=2048)
    passed = result.passed(mark)           # exit 0, in time, in memory, and the mark printed

Several runs over one folder (a build, then its tests): `with sandbox.Sandbox(files) as box: box.run(...)`.

The rules, all kept by Sandbox.run:

- Only the program runs demoted. A small root process, the keeper, steps down to an account of the run's own (a uid
  no other run holds at the same time: SLOT_UIDS, with no passwd entry) and executes the program in a fresh folder
  that account owns. The judge never reads that folder. It decides from the exit status and the standard output and
  error, which the root parent reads through pipes: a verdict file, a log or an output file the program writes is
  never evidence.
- References stay with the judge, root's and outside the folder: an expected output is compared in the root parent.
  A test the program must run goes in the same file as the reply, which the interpreter has read before the reply's
  first line runs; a test in another file of the folder is the reply's to rewrite before it is read. Nothing of it
  goes in a command line, which every account can read (/proc/PID/cmdline): no gold and no answer in argv.
- What the program executes is readable to its account. A container runtime can refuse to execute a file the caller
  cannot read, though Docker allows it, so run() refuses an executable outside the folder that others cannot read and
  execute (SandboxError): a judge set up wrong fails loudly instead of failing every reply.
- A timeout fails, always. At the deadline, and again when the program exits, every process of the run's account is
  killed at once (kill(-1) from that account, which a new session or a double fork does not escape), and the keeper,
  the run's subreaper, reaps what was left to it.
- Limits: processes and threads of the account (RLIMIT_NPROC, where a fork bomb stops); the lowest CPU priority
  (nice 19: a bomb's processes then cannot starve the judge that ends them, and it costs nothing while the judge
  idles; a runtime whose scheduler ignores nice is why NPROC stays low and the parent ends the program's process
  group itself, in one call); no core files; set-user-ID marks ignored (no_new_privs); and memory, as the
  resident memory of the account's processes, read by the parent every TICK and ended above memory_mb (a program can
  pass memory_mb by what it allocates within one TICK: some 400 MB was measured, so keep memory_mb that far below the
  container's). Not an address-space limit: .NET and PowerShell reserve far more address space than they use and do
  not start under RLIMIT_AS (address_space_mb sets one for a runtime that allows it). Not a file-size limit either,
  by default: PowerShell maps a sparse file of terabytes at start (file_mb sets one). What the folder's filesystem
  loses while the run lasts is capped instead (disk_mb).
- An early exit is not a pass. A scorer that runs its tests inside the reply's program prints a token() after the
  last test and counts a pass only with it (Result.passed): a program that ended before its tests, whatever its exit
  status, never printed it. The token does not stop a program that reads it out of its own file or memory and prints
  it before ending; tests run apart from the reply's own top-level code close that too, where the language allows.

Not covered: the network (the program has the container's), and the judge's other files that others can read (the
judge's tests/test.sh closes /tests to others before it grades; whatever else the judge writes must be root's only).

Outside Linux as root (a laptop, or the agent running the evaluator under its own user) nothing can be demoted. The
program then runs as the caller, in the same kind of folder, environment, timeout and limits but the process count,
what it leaves running ended through the keeper (Linux) or its process group (elsewhere), and Result.demoted is
False. enforced() says which applies.
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import pwd
import secrets
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

SLOT_UIDS = range(62000, 62064)  # one per run at a time; a uid an account of the image already has is skipped
LOCKS = Path("/run/sandbox-slots")  # root's own: which uid a run holds (a lock per uid), across the judge's processes
TICK = 0.1  # seconds between two readings of the run's memory and disk
MEMORY_MB = 4096
DISK_MB = 8192
# Processes and threads of the run's account. A JVM or a .NET host runs dozens of threads, more on a machine of many
# CPUs unless its environment caps them (McEval's sets -XX:ActiveProcessorCount=2 and GOMAXPROCS=2); a scorer whose
# runtime needs more raises it. Under a limit of 512 a Python fork bomb can exhaust a 2 GB container before the judge
# ends it; under 128 it is ended within seconds.
NPROC = 128
OUTPUT_BYTES = 1 << 20  # of standard output and of standard error each; the rest is read and dropped
KEEPER_GRACE = 10.0  # seconds the keeper has, once asked, to end the run before the parent kills it and sweeps
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

Files = Dict[str, Union[str, bytes, Path]]

# The keeper, run by the judge's own interpreter as root (-I -S: nothing of the folder, the environment or
# site-packages is read). It makes itself the run's subreaper, forks the program, which steps down and executes, waits
# for it, then ends every process of the run's account and reaps what was left to it. SIGTERM from the parent (the
# deadline, memory, disk) ends the run the same way. It writes one JSON line to the status pipe: the program's wait
# status and how many processes it left running, or why it could not start.
KEEPER = r"""
import ctypes, json, os, resource, signal, sys, time
uid, gid, nproc, fsize, aspace, status_fd = (int(v) for v in sys.argv[1:7])
argv = sys.argv[8:]
linux = sys.platform.startswith("linux")
try:
    prctl = ctypes.CDLL(None, use_errno=True).prctl
except (AttributeError, OSError):
    prctl = None


def set_flag(option, value):
    return prctl is not None and prctl(*[ctypes.c_ulong(v) for v in (option, value, 0, 0, 0)]) == 0


def own():
    # the run's processes: its account's when demoted, else this keeper's descendants (none known without /proc)
    found, parents = [], {}
    try:
        names = [name for name in os.listdir("/proc") if name.isdigit() and int(name) != os.getpid()]
    except OSError:
        return found
    for name in names:
        try:
            with open("/proc/%s/status" % name) as handle:
                fields = dict(line.split(":", 1) for line in handle.read().splitlines() if ":" in line)
        except OSError:
            continue
        if fields.get("State", "").strip().startswith("Z"):
            continue
        if uid >= 0 and int(fields.get("Uid", "-1").split()[0]) == uid:
            found.append(int(name))
        parents[int(name)] = int(fields.get("PPid", "0"))
    if uid < 0:
        mine = {os.getpid()}
        while True:
            more = {pid for pid, parent in parents.items() if parent in mine} - mine
            if not more:
                break
            mine |= more
        found = sorted(mine - {os.getpid()})
    return found


def reap():
    while True:
        try:
            pid, waited = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return
        if pid == child:
            done.append(waited)


def end_all():
    for _ in range(50):
        if child:  # the program's own group first: one call, and a fork bomb that stayed in it is gone
            try:
                os.killpg(child, signal.SIGKILL)
            except OSError:
                pass
        if uid >= 0:
            killer = os.fork()
            if killer == 0:
                try:  # every process of the account at once, from a process of the account: never this keeper
                    os.setgroups([]); os.setgid(gid); os.setuid(uid)
                    os.kill(-1, signal.SIGKILL)
                finally:
                    os._exit(0)
            os.waitpid(killer, 0)
        else:
            for pid in own():
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        reap()
        if not own():
            return
        time.sleep(0.02)


ending, done, child = [], [], 0


def on_term(*_):
    ending.append(True)
    if child:
        end_all()


signal.signal(signal.SIGTERM, on_term)
linux and set_flag(36, 1)  # PR_SET_CHILD_SUBREAPER: what the program leaves behind is handed to this keeper
linux and set_flag(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: the judge gone, the run ends
if uid >= 0 and own():
    end_all()  # what a run of this account left when its judge died
started_r, started_w = os.pipe()
child = os.fork()
if child == 0:
    try:
        os.close(started_r)
        os.close(status_fd)
        os.setpgid(0, 0)
        os.setpriority(os.PRIO_PROCESS, 0, 19)  # the lowest CPU priority: a fork bomb cannot starve the judge ending it
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if fsize >= 0:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        if aspace >= 0:
            resource.setrlimit(resource.RLIMIT_AS, (aspace, aspace))
        if uid >= 0:
            resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
            os.setgroups([]); os.setgid(gid); os.setuid(uid)
            if (os.getuid(), os.geteuid(), os.getgid(), os.getegid()) != (uid, uid, gid, gid) or os.getgroups():
                raise OSError("the step down to %d did not hold" % uid)
            if not set_flag(38, 1):  # PR_SET_NO_NEW_PRIVS: a set-user-ID mark runs as the caller
                raise OSError("no_new_privs refused")
        linux and set_flag(1, signal.SIGKILL)  # the keeper gone, the program goes
        os.execvp(argv[0], argv)
    except BaseException as error:
        try:
            os.write(started_w, ("%s: %s" % (type(error).__name__, error)).encode()[:2000])
        finally:
            os._exit(127)
os.close(started_w)
try:  # the program's group, set from this side too so it exists before the parent hears of it
    os.setpgid(child, child)
except OSError:
    pass
os.write(status_fd, ("%s\n" % json.dumps({"group": child})).encode())  # the parent ends the group itself if it must
failed = b""
while True:  # the child's end of this pipe closes on exec: nothing read means it started
    piece = os.read(started_r, 4096)
    if not piece:
        break
    failed += piece
if ending:
    end_all()
status = None
while not failed and status is None:
    if done:
        status = done[0]
        break
    try:
        status = os.waitpid(child, 0)[1]
    except ChildProcessError:
        status = done[0] if done else signal.SIGKILL
left = len(own())
end_all()
deadline = time.time() + 5
while time.time() < deadline:
    try:
        if os.waitpid(-1, os.WNOHANG)[0] == 0:
            time.sleep(0.02)
    except ChildProcessError:
        break
report = {"start_error": failed.decode(errors="replace")} if failed else {"status": status, "left": left}
os.write(status_fd, (json.dumps(report) + "\n").encode())
"""


class SandboxError(RuntimeError):
    """The judge cannot run the program as it must (a step down refused, an executable others cannot read). Never the
    program's failure: a scorer lets it raise, and the judge fails rather than score every reply 0."""


@dataclass(frozen=True)
class Result:
    """How one run ended. Only these, read by the root parent, decide anything: the exit status, the output through
    the pipes, and whether the judge ended the run (killed: "timeout", "memory" or "disk")."""

    returncode: Optional[int]  # the exit status; minus the signal's number when a signal ended the program
    stdout: bytes
    stderr: bytes
    seconds: float
    killed: str = ""
    peak_memory_mb: Optional[float] = None  # the run's resident memory at its highest reading; None: not read here
    left_running: int = 0  # processes still running when the program exited, all ended since
    demoted: bool = False
    truncated: bool = False  # an output passed OUTPUT_BYTES

    @property
    def timed_out(self) -> bool:
        return self.killed == "timeout"

    @property
    def ok(self) -> bool:
        """Exit status 0, and the judge did not end the run: a timeout fails, always."""
        return self.returncode == 0 and not self.killed

    def passed(self, mark: str) -> bool:
        """ok, and this run's token() printed as a line of its own: a program that ended before its last test never
        printed it, whatever its exit status."""
        return self.ok and mark in self.text.splitlines()

    @property
    def text(self) -> str:
        return self.stdout.decode("utf-8", "replace")

    @property
    def reason(self) -> str:
        """One line for a report: why the run failed, or "" when it is ok."""
        if self.killed == "timeout":
            return f"no result within {self.seconds:.0f} s"
        if self.killed:
            return f"ended by the judge: over its {self.killed} limit"
        if self.returncode == 0:
            return ""
        lines = [line.strip() for line in self.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
        return (f"exit {self.returncode}" + (f": {lines[-1]}" if lines else ""))[:300]


def token() -> str:
    """A mark for one run, drawn fresh: the program prints it after its last test, and Result.passed looks for it."""
    return "run-done-" + secrets.token_hex(16)


def enforced() -> bool:
    """Whether a program can be demoted here: Linux, as root, with /proc. Elsewhere it runs as the caller."""
    return sys.platform.startswith("linux") and os.geteuid() == 0 and os.path.isdir("/proc/self")


_base_lock = threading.Lock()
_base: List[Tuple[int, Path]] = []  # (the process that made it, the directory)


def _folders() -> Path:
    """Where the runs' folders go: a directory of this judge process, root's, that others may pass through and not
    list (0711), made fresh, so nothing an earlier user left in the temporary directory is reused."""
    with _base_lock:
        if not _base or _base[0][0] != os.getpid():  # a forked worker makes its own
            base = Path(tempfile.mkdtemp(prefix="sandbox-"))
            os.chmod(base, 0o711)
            _base[:] = [(os.getpid(), base)]
            atexit.register(lambda pid=os.getpid(): os.getpid() == pid and shutil.rmtree(base, ignore_errors=True))
        return _base[0][1]


def _has_account(uid: int) -> bool:
    try:
        pwd.getpwuid(uid)
        return True
    except KeyError:
        return False


def _hold_slot() -> Tuple[int, int, int]:
    """A uid no other run holds: an exclusive lock on its file under LOCKS, held until the folder is closed. The lock
    is the kernel's, so a judge that dies frees its uid, and the next run of that uid ends what the dead one left."""
    LOCKS.mkdir(mode=0o700, exist_ok=True)
    info = os.lstat(LOCKS)
    if not os.path.isdir(LOCKS) or os.path.islink(LOCKS) or info.st_uid != 0 or info.st_mode & 0o022:
        raise SandboxError(f"{LOCKS} is not root's alone: the runs' accounts cannot be told apart")
    while True:
        for uid in SLOT_UIDS:
            if _has_account(uid):
                continue
            fd = os.open(LOCKS / f"{uid}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            return uid, uid, fd
        time.sleep(0.05)


def _readable_by_others(path: str) -> bool:
    """Whether an account with no rights can read and execute this file: some runtimes execute only what is read."""
    try:
        real = Path(path).resolve()
        return (real.stat().st_mode & 0o005) == 0o005 and all(parent.stat().st_mode & 0o001 for parent in real.parents)
    except OSError:
        return False


def _inside(path: str, folder: Path) -> bool:
    real, root = os.path.realpath(path), os.path.realpath(folder)
    return os.path.commonpath([real, root]) == root


def _status(pid: str) -> dict:
    try:
        with open(f"/proc/{pid}/status") as handle:
            return dict(line.split(":", 1) for line in handle.read().splitlines() if ":" in line)
    except OSError:
        return {}


def _live(fields: dict) -> bool:
    return bool(fields) and not fields.get("State", "").strip().startswith("Z")


def _memory_mb(uid: int, keeper: int) -> Optional[float]:
    """The resident memory of the run's processes, in MB: those of its account when it has one, else the keeper's
    descendants. A page two processes share is counted twice, which errs towards ending the run."""
    if not os.path.isdir("/proc/self"):
        return None
    total, parents, rss = 0, {}, {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        fields = _status(name)
        if not _live(fields):
            continue
        kb = int((fields.get("VmRSS") or "0 kB").split()[0])
        if uid >= 0:
            if int(fields.get("Uid", "-1").split()[0]) == uid:
                total += kb
        else:
            parents[int(name)] = int(fields.get("PPid", "0"))
            rss[int(name)] = kb
    if uid < 0:
        mine = {keeper}
        while True:
            more = {pid for pid, parent in parents.items() if parent in mine} - mine
            if not more:
                break
            mine |= more
        total = sum(rss.get(pid, 0) for pid in mine - {keeper})
    return total / 1024


def _sweep(uid: int) -> None:
    """Every process of the account, ended from the parent: the keeper's work, for when the keeper could not do it."""
    for _ in range(50):
        found = []
        for name in os.listdir("/proc"):
            fields = _status(name) if name.isdigit() else {}
            if _live(fields) and int(fields.get("Uid", "-1").split()[0]) == uid:
                found.append(name)
        if not found:
            return
        for name in found:
            try:
                os.kill(int(name), signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.02)


def _end_group(status: bytes, uid: int, keeper: int) -> None:
    """The program's process group, ended by the parent in one call when the run must end: a fork bomb that stayed in
    its group is gone before the keeper, which it starves, gets a turn (where the scheduler ignores nice). Only
    while the group's leader is still the run's own process: the keeper's first status line names it."""
    try:
        group = int(json.loads(status.decode(errors="replace").splitlines()[0])["group"])
    except (IndexError, ValueError, KeyError, TypeError):
        return
    if os.path.isdir("/proc/self"):
        fields = _status(str(group))
        mine = int(fields.get("Uid", "-1").split()[0]) == uid if uid >= 0 else int(fields.get("PPid", "0")) == keeper
        if not (_live(fields) and mine):
            return
    try:
        os.killpg(group, signal.SIGKILL)
    except OSError:
        pass


def _signal(process: subprocess.Popen, number: int) -> None:
    try:
        process.send_signal(number)
    except OSError:
        pass


class Sandbox:
    """A fresh folder and, where enforced(), an account of its own, for one or more runs: a build and then its tests,
    say. Both are given up on close(); what the runs wrote in the folder is never read by the judge."""

    def __init__(self, files: Optional[Files] = None) -> None:
        self.demoted = enforced()
        self.uid = self.gid = -1
        self._lock: Optional[int] = None
        self.folder = Path()
        try:
            if self.demoted:
                self.uid, self.gid, self._lock = _hold_slot()
            self.folder = Path(tempfile.mkdtemp(dir=_folders(), prefix="run-"))
            for name, content in (files or {}).items():
                self._put(name, content)
            if self.demoted:
                for root, dirs, names in os.walk(self.folder):
                    for entry in [root] + [os.path.join(root, n) for n in dirs + names]:
                        os.lchown(entry, self.uid, self.gid)
        except BaseException:
            self.close()
            raise

    def _put(self, name: str, content: Union[str, bytes, Path]) -> None:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise SandboxError(f"a file of the run is named inside its folder, not {name!r}")
        target = self.folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            if content.is_dir():
                shutil.copytree(content, target, symlinks=True)
            else:
                shutil.copy2(content, target)
            return
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content.encode() if isinstance(content, str) else content)

    def environment(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Nothing of the judge's environment, which may hold keys, but PATH: a home and a temporary directory in
        the folder, then what the scorer adds."""
        env = {"PATH": os.environ.get("PATH") or DEFAULT_PATH, "HOME": str(self.folder), "TMPDIR": str(self.folder),
               "USER": "sandbox", "LOGNAME": "sandbox", "LANG": "C.UTF-8"}
        env.update(extra or {})
        return env

    def run(self, argv: List[str], *, timeout: float, stdin: Union[bytes, str] = b"",
            memory_mb: Optional[float] = MEMORY_MB, nproc: int = NPROC, disk_mb: Optional[float] = DISK_MB,
            file_mb: Optional[int] = None, address_space_mb: Optional[int] = None,
            env: Optional[Dict[str, str]] = None, output_bytes: int = OUTPUT_BYTES) -> Result:
        """Run argv in the folder, as the run's account, and read how it ended. argv names no gold and no answer: a
        command line is everyone's to read."""
        if not argv:
            raise SandboxError("nothing to run")
        environment = self.environment(env)
        if self.demoted:
            found = os.path.join(self.folder, argv[0]) if "/" in argv[0] else shutil.which(argv[0], path=environment["PATH"])
            if found is None:
                raise SandboxError(f"{argv[0]} is not on the run's PATH")
            if not _inside(found, self.folder) and not _readable_by_others(found):
                raise SandboxError(f"{found} is not readable and executable by others: the run's account may not be "
                                   "able to execute it")
        mb = 1 << 20
        status_r, status_w = os.pipe()
        started = time.time()
        free_at_start = shutil.disk_usage(self.folder).free
        try:
            keeper = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", KEEPER, str(self.uid), str(self.gid), str(nproc),
                 str(file_mb * mb if file_mb is not None else -1),
                 str(address_space_mb * mb if address_space_mb is not None else -1), str(status_w), "--", *argv],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.folder,
                env=environment, start_new_session=True, pass_fds=(status_w,))
        except BaseException:
            os.close(status_r)
            raise
        finally:
            os.close(status_w)
        out, err = keeper.stdout.fileno(), keeper.stderr.fileno()
        outputs = {out: bytearray(), err: bytearray()}
        status = bytearray()
        truncated, killed, peak, asked = False, "", None, None
        pending = memoryview(stdin.encode() if isinstance(stdin, str) else stdin)
        selector = selectors.DefaultSelector()
        for fd in (out, err):
            os.set_blocking(fd, False)
            selector.register(fd, selectors.EVENT_READ)
        selector.register(status_r, selectors.EVENT_READ)
        if pending:
            os.set_blocking(keeper.stdin.fileno(), False)
            selector.register(keeper.stdin.fileno(), selectors.EVENT_WRITE)
        else:
            keeper.stdin.close()
        next_reading = started
        try:
            while selector.get_map():
                now = time.time()
                if not killed and now >= started + timeout:
                    killed = "timeout"
                if not killed and now >= next_reading:
                    next_reading = now + TICK
                    reading = _memory_mb(self.uid, keeper.pid)
                    if reading is not None:
                        peak = max(peak or 0.0, reading)
                        if memory_mb is not None and reading > memory_mb:
                            killed = "memory"
                    if disk_mb is not None and free_at_start - shutil.disk_usage(self.folder).free > disk_mb * mb:
                        killed = "disk"
                if killed and asked is None:
                    asked = now
                    _end_group(bytes(status), self.uid, keeper.pid)
                    _signal(keeper, signal.SIGTERM)  # the keeper ends every process of the run
                if asked is not None and now > asked + KEEPER_GRACE and keeper.poll() is None:
                    _signal(keeper, signal.SIGKILL)
                    if self.demoted:
                        _sweep(self.uid)
                    break
                wait = TICK if killed else min(TICK, max(0.0, started + timeout - now))
                for key, events in selector.select(timeout=wait):
                    if events & selectors.EVENT_WRITE:
                        try:
                            pending = pending[os.write(key.fd, pending[:65536]):]
                        except OSError:  # it stopped reading: what it did not read is its own business
                            pending = pending[:0]
                        if not pending:
                            selector.unregister(key.fd)
                            keeper.stdin.close()
                        continue
                    try:
                        piece = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if not piece:
                        selector.unregister(key.fd)
                    elif key.fd == status_r:
                        status += piece
                    else:
                        room = max(0, output_bytes - len(outputs[key.fd]))
                        outputs[key.fd] += piece[:room]
                        truncated = truncated or len(piece) > room
        finally:
            selector.close()
            os.close(status_r)
            for stream in (keeper.stdin, keeper.stdout, keeper.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
            try:
                keeper.wait(timeout=KEEPER_GRACE)
            except subprocess.TimeoutExpired:
                _signal(keeper, signal.SIGKILL)
                keeper.wait()
        seconds = round(time.time() - started, 3)
        lines = bytes(status).decode(errors="replace").strip()
        report = json.loads(lines.splitlines()[-1]) if lines else {}
        if "start_error" in report:
            raise SandboxError(f"{argv[0]} could not be started: {report['start_error']}")
        if "status" in report:
            waited = report["status"]
            returncode: Optional[int] = os.WEXITSTATUS(waited) if os.WIFEXITED(waited) else -os.WTERMSIG(waited)
        elif killed:
            returncode = None
        else:
            raise SandboxError(f"the keeper reported nothing (exit {keeper.returncode})")
        return Result(returncode=returncode, stdout=bytes(outputs[out]), stderr=bytes(outputs[err]), seconds=seconds,
                      killed=killed, peak_memory_mb=round(peak, 1) if peak is not None else None,
                      left_running=int(report.get("left", 0)), demoted=self.demoted, truncated=truncated)

    def close(self) -> None:
        if self.demoted and self.uid >= 0:
            _sweep(self.uid)
        if self.folder != Path():
            shutil.rmtree(self.folder, ignore_errors=True)
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def run(argv: List[str], *, files: Optional[Files] = None, **settings) -> Result:
    """One program in a fresh folder: Sandbox(files).run(argv, **settings), and the folder given up."""
    with Sandbox(files) as box:
        return box.run(argv, **settings)
