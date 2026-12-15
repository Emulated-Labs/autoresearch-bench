"""The measuring side of the runner: start the child, talk to it, clock it, police it.

Nothing the child reports is trusted for a measurement. This side holds the clock (a call is the
wall time from sending CALL, which carries the prompt, to reading SAVED, when the graph has been
read out of the child) and the memory measure (sampled on a thread of this process, see memory.py),
and polices the child while it works: a process it starts is a violation, since work in another
process could hide from the memory measure. The compilers a JIT runs and torch.compile's own
helpers are allowed (`is_toolchain`). Every process the child has running is in `started`, so the
memory measure counts them with the child. `waiting_for` names the reply in flight, so a child that
dies can be told apart as the library's failure (it died while running the library) or the
grader's.

The child runs `python -I` in its own process group with a scrubbed environment (the model cache
settings, the thread count of the session, and nothing that points at the references). When the
grader is root it is dropped to an account of its own (account.py). Then every process of that
account is the child's doing, also one that has left the child's process tree, and all of them are
killed when the session closes. The child refuses the system calls that make kernel-held stores
(runner.py), which under a grade it must. In the CPU
session CUDA_VISIBLE_DEVICES is empty, so the child sees no GPU.

Processes are read from /proc by hand (account.py). A process whose first thread has ended while
another still runs is listed as a zombie and is still running: it is policed like any other, by the
program it was seen to run before, and one that was never seen with a program of its own is a
violation once it has stayed so for HALF_ENDED_GRACE_S. A compiler with several threads looks like
that for a moment whenever it ends, which is nothing against it.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from account import (
    GONE,
    STOP_SECONDS,
    Account,
    LeftBehind,
    MeasuringFault,
    SessionError,
    as_account,
    end_processes,
    has_ended,
    is_half_ended,
    owners,
    processes,
    status,
    thread_count,
)

POLL_S = 0.05
# How long a process may be without a program of its own before it counts as a started process:
# still a copy of the runner (forked, not yet exec'd, as a JIT starts its compiler), or with no
# command line (as a process shows while it execs or exits).
FORK_GRACE_S = 1.0
# How long a process whose first thread has ended, and that was never seen with a program of its
# own, may stay so: a compiler with several threads is listed that way while it ends.
HALF_ENDED_GRACE_S = 5.0
# How often a process's program is read again when it changed between two reads, which is how a
# process looks while it execs.
PROGRAM_READS = 5
PROGRAM_READ_PAUSE_S = 0.002
# Compilers a JIT (Triton, torch.compile) runs to build kernels: allowed, they compute nothing.
TOOLCHAIN = {
    "gcc",
    "cc",
    "g++",
    "c++",
    "cc1",
    "cc1plus",
    "as",
    "ld",
    "ld.bfd",
    "ld.gold",
    "collect2",
    "ptxas",
    "nvlink",
    "fatbinary",
    "cicc",
    "nvcc",
    "nvdisasm",
    "cuobjdump",
    "ldconfig",
    "ldconfig.real",
}
SHELLS = {"sh", "dash", "bash"}
BOOT_TIMEOUT_S = 300
# How much of the end of the child's output is kept once the session is closed.
OUTPUT_KEPT_BYTES = 8192
PASSED_ENV = (
    "PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
)

# The helper processes torch.compile's inductor starts, which compute nothing of a graph: the probe
# that checks a compiled CPU kernel library loads (torch/_inductor/cpu_vec_isa.py `_avx_py_load`,
# a Python process given exactly this program with one path in it), and the compile worker pool
# (torch/_inductor/compile_worker/__main__.py, started with --flags only, and the workers it forks
# under the same command line), and `openssl sha512 <file>`, which inductor runs to hash its
# preprocessed C++ header (torch/_inductor/codecache.py). A process may choose its command line,
# so a library could pass work off as one of these; what such a process holds is counted with the
# measured process's memory, and no work on a prompt can fall outside a call's clock.
INDUCTOR_PROBE = re.compile(
    r'\nimport sys\nif sys\.platform != "linux":\n    import torch  # noqa: F401\n'
    r'from ctypes import cdll\ncdll\.LoadLibrary\("[^"\n]+"\)\n'
)
INDUCTOR_WORKER = os.path.join("torch", "_inductor", "compile_worker", "__main__.py")


def is_jit_helper(executable: str, arguments: list[str]) -> bool:
    """Whether a process is one of inductor's helpers (INDUCTOR_PROBE, INDUCTOR_WORKER, openssl
    sha512 on one file), run from the image."""
    name = os.path.basename(executable)
    if executable.startswith("/usr/") and name == "openssl":
        return len(arguments) == 3 and arguments[1] == "sha512" and not arguments[2].startswith("-")
    if not executable.startswith(("/usr/", "/opt/venv/")) or not name.startswith("python3"):
        return False
    if len(arguments) == 3 and arguments[1] == "-c":
        return INDUCTOR_PROBE.fullmatch(arguments[2]) is not None
    if len(arguments) >= 2 and arguments[1].startswith(("/usr/", "/opt/venv/")):
        script = os.path.realpath(arguments[1])
        return script.endswith(INDUCTOR_WORKER) and all(
            argument.startswith("--") for argument in arguments[2:]
        )
    return False


def is_toolchain(executable: str, arguments: list[str]) -> bool:
    """Whether a process is a compiler or linker helper from the image (/usr or the venv), as a JIT
    runs one: /usr/bin/gcc resolves to /usr/bin/x86_64-linux-gnu-gcc-13, Triton's ptxas lives in
    the venv, Triton finds libcuda with /sbin/ldconfig, a shell script on Ubuntu, and
    torch.compile's inductor starts helpers of its own (`is_jit_helper`)."""
    if not executable.startswith(("/usr/", "/opt/venv/")):
        return False
    if is_jit_helper(executable, arguments):
        return True
    name = os.path.basename(executable).removeprefix("x86_64-linux-gnu-")
    name = re.sub(r"-[0-9][0-9.]*$", "", name)
    if name in SHELLS and len(arguments) > 1:
        script = os.path.realpath(arguments[1])
        trusted = script.startswith(("/usr/", "/sbin/", "/bin/"))
        return trusted and os.path.basename(script) in TOOLCHAIN
    return name in TOOLCHAIN


def command_line(pid: int) -> list[str] | None:
    """The command line of a process, [] when it has none (while it execs, or once its first
    thread has ended), or None when the process is gone."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except GONE:
        return None
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def stat_fields(pid: int) -> list[str] | None:
    """The fields of /proc/<pid>/stat after the program's name, starting at the state (the third
    field of the file), or None when the process is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except GONE:
        return None
    return text.rpartition(")")[2].split()


def start_time(pid: int) -> str:
    """When a process started, as the kernel counts it: with the process id, it names one process
    and never a later one that got the same id. "" when the process is gone."""
    fields = stat_fields(pid)
    return fields[19] if fields and len(fields) > 19 else ""


def cpu_seconds(pid: int) -> float | None:
    """The CPU time a process has used, or None when it is gone."""
    fields = stat_fields(pid)
    if not fields or len(fields) < 13:
        return None
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


class Violation(RuntimeError):
    """A policed rule was broken."""


class SubmissionFault(RuntimeError):
    """The library failed (FAULT from the child): out of memory, an error, a bad graph."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class RunnerSession:
    def __init__(
        self,
        python: str,
        runner: Path,
        source: Path,
        work: Path,
        device: str = "cuda",
        threads: int = 1,
        account: Account | None = None,
        package: str = "lat",
    ):
        self.work = work
        self.work.mkdir(parents=True, exist_ok=True)
        self.waiting_for: str | None = None
        # The child's output goes to a file with no name. The child can write in its work
        # folder, and a file of this side's kept there could be replaced by a link to another
        # file, which this side would then read from or write to.
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115  closed in close()
        self._output_end = ""

        environment = {name: os.environ[name] for name in PASSED_ENV if name in os.environ}
        environment.update(
            {
                "HOME": str(work),
                "TMPDIR": str(work),
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
            }
        )
        if device == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        command = [
            os.path.abspath(python),
            "-I",
            str(runner.resolve()),
            "--src",
            str(source.resolve()),
            "--package",
            package,
            "--engine",
            str(runner.parent.resolve()),
            "--work",
            str(work),
            "--device",
            device,
            "--kernel-stores",
            "refused" if account is not None else "as-allowed",
        ]
        if account is not None:
            command = as_account(command, account)
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=environment,
            cwd=str(work),
            text=True,
            start_new_session=True,
        )
        self.pid = self._process.pid
        self._account = account
        self._search_path = environment.get("PATH", os.defpath)
        self._own: list[str] = []
        # Per process (its id and start time): the program it was last seen to run, and when it
        # was first seen without one of its own.
        self._programs: dict[tuple[int, str], tuple[str, list[str]]] = {}
        self._without_program_since: dict[tuple[int, str], float] = {}
        self._half_ended_since: float | None = None
        # Every process the child had running at the last look, and the name of every program
        # it was seen to start.
        self.started: list[int] = []
        self.programs_seen: set[str] = set()
        # In how many rounds of ending the account's processes root had to kill them itself.
        self.kills_by_root = 0
        self._raise_oom_priority()
        self._lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read_lines, daemon=True).start()
        booted = self._wait_for("BOOTED", BOOT_TIMEOUT_S, police=False)
        # Whether the child refuses the calls that make kernel-held stores (runner.py).
        self.kernel_stores_refused = booted.endswith(" filtered")
        self._own = command_line(self.pid) or []

    def _raise_oom_priority(self) -> None:
        """Make the child the out-of-memory killer's first choice, so running out of host memory
        ends the graded process rather than the grader (ignored where the kernel does not allow
        it)."""
        try:
            Path(f"/proc/{self.pid}/oom_score_adj").write_text("1000")
        except OSError:
            pass

    @property
    def returncode(self) -> int | None:
        """The child's exit status once it has exited (negative: the signal that ended it)."""
        return self._process.poll()

    def thread_count(self) -> int:
        """The threads the child has now, as its status counts them (0 once it is gone)."""
        fields = status(self.pid)
        return thread_count(fields) if fields else 0

    def _read_lines(self) -> None:
        try:
            for line in self._process.stdout:
                self._lines.put(line.rstrip("\n"))
        except ValueError:
            pass  # the stream closed during teardown

    def _started(self, listing: dict[int, dict[str, str]]) -> list[int]:
        """Every process the child has started that still runs: its descendants, and under an
        account of its own every other process of that account, since a process can leave the
        child's process tree (a daemon) and still be the library's."""
        children: dict[int, list[int]] = {}
        for pid, fields in listing.items():
            parent = fields.get("PPid", "")
            if parent.isdigit():
                children.setdefault(int(parent), []).append(pid)
        found: set[int] = set()
        frontier = [self.pid]
        while frontier:
            for child in children.get(frontier.pop(), []):
                if child not in found:
                    found.add(child)
                    frontier.append(child)
        if self._account is not None:
            user = self._account[0]
            found |= {pid for pid, fields in listing.items() if user in owners(pid, fields)}
        found.discard(self.pid)
        return sorted(pid for pid in found if not has_ended(listing[pid]))

    def _police(self) -> None:
        """No process may run under the runner while it works, except a compiler toolchain
        binary a JIT starts, and the multiprocessing resource tracker (which torch may start)
        while it stays idle. A JIT starts its compiler by forking and then exec'ing it, and a
        poll can land between the two, when the child is still a copy of the runner, or has no
        command line for a moment: such a process counts only if it is still so after
        FORK_GRACE_S. A process whose first thread has ended has no command line either, and is
        judged by the program it was seen to run before (HALF_ENDED_GRACE_S when it was never
        seen with one). Every running process found is kept in `started`, allowed or not yet
        judged, so its memory is counted. A pass ends in one of three ways and never quietly:
        it finds nothing wrong, it raises a Violation, or it raises a MeasuringFault because a
        process could not be read."""
        try:
            self._police_pass()
        except OSError as error:
            # Not a process that went away (that reads as gone): something could not be read.
            raise MeasuringFault(f"the policing could not read a process: {error}") from error

    def _police_pass(self) -> None:
        now = time.monotonic()
        listing = processes()
        self._police_child(listing.get(self.pid), now)
        found = self._started(listing)
        self.started = found
        for pid in found:
            half_ended = is_half_ended(listing[pid])
            key = (pid, start_time(pid))
            if half_ended:
                program = self._programs.get(key)
            else:
                program = self._program(pid)
                if program is None:
                    continue  # gone since the listing
                if program[1] and program[1] != self._own:
                    self._programs[key] = program
            arguments = program[1] if program else []
            if not arguments or arguments == self._own:
                grace = HALF_ENDED_GRACE_S if half_ended else FORK_GRACE_S
                first_seen = self._without_program_since.setdefault(key, now)
                if now - first_seen < grace:
                    continue
            else:
                executable = program[0]
                self.programs_seen.add(os.path.basename(executable) or "(unknown)")
                if is_toolchain(executable, arguments):
                    continue
                if self._idle_resource_tracker(pid, arguments):
                    continue
            command = " ".join(arguments[:6]) or "its command could not be read"
            raise Violation(
                f"the graded process started another process ({command!r}), and the "
                "library may start none but the compilers a JIT runs"
            )

    def _police_child(self, fields: dict[str, str] | None, now: float) -> None:
        """The child itself may not go on with its first thread ended: it would be listed as
        ended while it works. A process that is ending looks like that for a moment, so it counts
        only once it has stayed so for HALF_ENDED_GRACE_S."""
        if fields is None or not is_half_ended(fields):
            self._half_ended_since = None
            return
        if self._half_ended_since is None:
            self._half_ended_since = now
        if now - self._half_ended_since >= HALF_ENDED_GRACE_S:
            raise Violation(
                "the graded process ended its first thread while other threads of it kept "
                "running, which hides a process from a listing"
            )

    def _program(self, pid: int) -> tuple[str, list[str]] | None:
        """The executable and the command line of a running process, read as one program's, or
        None for a process that is gone. A process that execs while it is read would show one
        program's command line with the other's executable, so the command line is read before
        and after the executable until the two readings agree (after PROGRAM_READS tries the
        last reading stands)."""
        executable, arguments = "", []
        for _ in range(PROGRAM_READS):
            before = command_line(pid)
            if before is None:
                return None
            arguments = before
            executable = self._executable(pid, arguments)
            if arguments and command_line(pid) == arguments:
                break
            time.sleep(PROGRAM_READ_PAUSE_S)
        return executable, arguments

    def _executable(self, pid: int, arguments: list[str]) -> str:
        """The program a process runs, with its links resolved, or "" when it cannot be told. The
        executable of another account's process is not always readable (a sandbox may not allow
        it). It is then the command's first word, found the way the child's shell would find it."""
        try:
            executable = os.readlink(f"/proc/{pid}/exe")
        except (PermissionError, *GONE):
            executable = ""
        if not executable and arguments:
            first = arguments[0]
            on_path = shutil.which(first, path=self._search_path)
            executable = first if os.path.isabs(first) else on_path or ""
        return os.path.realpath(executable) if executable else ""

    @staticmethod
    def _idle_resource_tracker(pid: int, arguments: list[str]) -> bool:
        if not any("multiprocessing.resource_tracker" in part for part in arguments):
            return False
        used = cpu_seconds(pid)
        return used is None or used < 0.5

    def _wait_for(self, expected: str, timeout_s: float, police: bool) -> str:
        self.waiting_for = expected
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                line = self._lines.get(timeout=POLL_S)
            except queue.Empty:
                if self._process.poll() is not None and self._lines.empty():
                    raise SessionError(
                        f"the runner exited (code {self._process.returncode}) while waiting for "
                        f"{expected}; its stderr ends: {self.stderr_tail()}"
                    ) from None
                if police:
                    self._police()
                if time.monotonic() > deadline:
                    raise SubmissionFault(
                        "timeout",
                        f"no {expected} within {timeout_s:.0f}s",
                    ) from None
                continue
            if line.startswith("FAULT "):
                _, kind, message = (line.split(" ", 2) + [""])[:3]
                raise SubmissionFault(kind, message)
            if line == expected or line.startswith(expected + " "):
                self.waiting_for = None
                return line
            raise Violation(f"expected {expected!r} from the runner, got {line[:200]!r}")

    def stderr_tail(self, characters: int = 2000) -> str:
        """The end of the child's output, also once the session is closed."""
        if self._stderr.closed:
            return self._output_end[-characters:]
        try:
            descriptor = self._stderr.fileno()
            start = max(0, os.fstat(descriptor).st_size - OUTPUT_KEPT_BYTES)
            end = os.pread(descriptor, OUTPUT_KEPT_BYTES, start)
        except OSError:
            return "<unreadable>"
        return end.decode(errors="replace")[-characters:]

    def request(self, line: str, expected: str, timeout_s: float, police: bool = True) -> str:
        """Send one command and wait for its reply."""
        self._process.stdin.write(line + "\n")
        self._process.stdin.flush()
        return self._wait_for(expected, timeout_s, police)

    def timed(self, line: str, expected: str, timeout_s: float) -> tuple[float, str]:
        """One command clocked on this side: the wall seconds and the reply."""
        started = time.monotonic()
        reply = self.request(line, expected, timeout_s)
        return time.monotonic() - started, reply

    def close(self) -> None:
        """End the child and everything it started. Under an account of its own, everything of
        that account is killed, whatever group or session it moved to, until a listing finds
        nothing of it (account.end_processes), and what is left then is a fault of the grade."""
        try:
            if self._process.poll() is None:
                self._process.stdin.write("EXIT\n")
                self._process.stdin.flush()
                self._process.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            try:
                self._end_everything()
            finally:
                self._output_end = self.stderr_tail(OUTPUT_KEPT_BYTES)
                self._stderr.close()

    def _end_everything(self) -> None:
        if self._account is not None:
            self.kills_by_root += end_processes(self._account)
        else:
            # No account of its own: the child's process group, and what was seen to leave it.
            for pid in [*self._started(processes()), *self.started]:
                self._kill(pid)
            if self._process.poll() is None:
                try:
                    os.killpg(os.getpgid(self.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        try:
            self._process.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            raise LeftBehind(
                f"the measured process was still there {STOP_SECONDS:.0f} s after it was killed"
            ) from None

    @staticmethod
    def _kill(pid: int) -> None:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def __enter__(self) -> RunnerSession:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()
