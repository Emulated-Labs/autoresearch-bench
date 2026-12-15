"""Call a protocol's probe() once, in a process of its own, and take back only its array.

    call = run_probe(source, rows, seed)
    call.array, call.seconds

This is the only place a protocol's code runs. The process gets the file, a numpy Generator seeded
with `seed`, 8 threads, and limits on its time, its memory and what it may write. It hands back
one .npy file, which is checked here (its header before anything is allocated, then its values)
and not trusted. The file is read through a handle on the process's folder that was opened before
the process started, so the process cannot point this reader at a file anywhere else. Everything
that happens to the array afterwards is the experiment's own code.

A grade passes `account`: the process then runs as that account, which owns nothing but its own
scratch folder, so the protocol's code can read neither the grader nor the seeds of the
experiments it is about to be measured with, and every process of that account is killed when the
call ends. Without `account` the process runs as you, with the same limits.
"""

from __future__ import annotations

import ctypes
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUT_DIMENSION = 784
ARRAY_NAME = "probe.npy"  # the one file the process hands back, in its own folder
PROBE_SECONDS = 120  # how long probe() may take, on the clock
ADDRESS_SPACE_BYTES = 8 * 1024**3
FILE_BYTES = 160 * 1024**2  # room for 40000 rows of float32, and not for much more
PROCESSES = 4096
ERROR_CHARACTERS = 500  # how much of the process's last words an error keeps
THREADS = 8  # what numpy and torch get in the process, the same in a grade and anywhere else
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
# How long an account's processes get to be gone after they are killed, and the pause between
# two looks. A killed program with many working threads is not gone at once.
STOP_SECONDS = 60.0
STOP_PAUSE_SECONDS = 0.05
PR_SET_NO_NEW_PRIVS = 38

# Loaded here and not in the hook that runs between fork and exec, where nothing may be allocated.
LIBC = ctypes.CDLL(None, use_errno=True)

# What the process runs. The limits are set first, before the protocol is read. Every numpy
# function used after the protocol is imported is taken beforehand, because the protocol shares
# this numpy and could replace them.
RUNNER = r'''
import os, resource, sys
for name, value in zip(("RLIMIT_FSIZE", "RLIMIT_AS", "RLIMIT_NPROC"), os.environ.pop("PROBE_LIMITS").split(":")):
    limit = getattr(resource, name)
    ceiling = resource.getrlimit(limit)[1]
    value = int(value) if ceiling == resource.RLIM_INFINITY else min(int(value), ceiling)
    resource.setrlimit(limit, (value, value))

import importlib.util
import numpy
asarray, ascontiguousarray, save = numpy.asarray, numpy.ascontiguousarray, numpy.save
float32, default_rng = numpy.dtype(numpy.float32), numpy.random.default_rng
entry, rows, seed, out, dimension = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])

spec = importlib.util.spec_from_file_location("protocol", entry)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
array = asarray(module.probe(rows, default_rng(seed)))
if array.dtype != float32:
    raise TypeError(f"probe() must return float32, got {array.dtype}")
if array.shape != (rows, dimension):
    raise ValueError(f"probe() returned {array.shape}, expected {(rows, dimension)}")
save(out, ascontiguousarray(array), allow_pickle=False)
'''


class ProbeError(Exception):
    """probe() could not be called, or did not return what the contract asks for. This is a fault
    of the protocol, never of the machine."""


@dataclass(frozen=True)
class ProbeCall:
    """What one call of probe() gave back: its array, how long the call took, and how many
    processes it left behind that had to be killed (counted only when it ran as an account of
    its own)."""

    array: np.ndarray
    seconds: float
    processes_killed: int


def as_account(account: pwd.struct_passwd) -> Callable[[], None]:
    """The hook that turns the new process into `account` for good, before it runs anything: no
    groups, no way back to root, and no gaining privileges through a set-uid program."""

    def become() -> None:
        if LIBC.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        os.setgroups([])
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)

    return become


def processes_of(account: pwd.struct_passwd) -> list[int]:
    """The processes of `account` that can still run. A process is the account's when its
    status says so, or when its folder in /proc belongs to the account. One that has ended and
    only waits to be collected (a zombie) runs nothing. A process whose first thread has ended
    while another still runs is listed as a zombie too, with more than one thread in its status,
    and that one counts as running."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            folder_user = os.stat(f"/proc/{name}").st_uid
            status = Path(f"/proc/{name}/status").read_text()
        except OSError:  # it ended while we looked
            continue

        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        if "State" not in fields:
            raise RuntimeError(f"/proc/{name}/status does not give the state of the process")
        users = {folder_user, *(int(user) for user in fields.get("Uid", "").split())}
        zombie = fields["State"].strip().startswith("Z")
        threads = int(fields.get("Threads", "1").strip() or 1)
        ended = zombie and threads <= 1
        if account.pw_uid in users and not ended:
            found.append(int(name))
    return found


def stop_account(account: pwd.struct_passwd) -> int:
    """Kill every process `account` still has, and return how many there were. A probe can start
    processes that leave its process group, and none of them may be running while the experiment
    is."""
    killed: set[int] = set()
    deadline = time.monotonic() + STOP_SECONDS
    while True:
        running = processes_of(account)
        if not running:
            return len(killed)
        if time.monotonic() > deadline:
            raise RuntimeError(f"processes of {account.pw_name} were not gone {STOP_SECONDS:.0f} s after they were killed")
        for process in running:
            try:
                os.kill(process, signal.SIGKILL)
            except ProcessLookupError:
                pass
        killed.update(running)
        time.sleep(STOP_PAUSE_SECONDS)


def read_array(folder: int, rows: int) -> np.ndarray:
    """The array the process left in its folder (an open handle on it), read only after its
    header is checked: numpy's own loader allocates whatever shape a header claims, and this file
    is not trusted. The file is never reached through a link."""
    try:
        descriptor = os.open(ARRAY_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except OSError as error:
        raise ProbeError(f"probe() left no array that can be opened: {error.strerror}") from error
    status = os.fstat(descriptor)
    if not stat.S_ISREG(status.st_mode):
        os.close(descriptor)
        raise ProbeError("probe() left something that is not a regular file")

    with os.fdopen(descriptor, "rb") as file:
        try:
            version = np.lib.format.read_magic(file)
            if version == (1, 0):
                header = np.lib.format.read_array_header_1_0(file, max_header_size=1024)
            elif version == (2, 0):
                header = np.lib.format.read_array_header_2_0(file, max_header_size=1024)
            else:
                raise ValueError(f"unsupported .npy version {version}")
        except (ValueError, TypeError, EOFError, UnicodeError, RecursionError, MemoryError, OverflowError) as error:
            raise ProbeError(f"the array probe() left has an invalid header: {error}") from error

        shape, fortran_order, dtype = header
        if shape != (rows, INPUT_DIMENSION):
            raise ProbeError(f"probe() returned {shape}, expected {(rows, INPUT_DIMENSION)}")
        if np.dtype(dtype) != np.dtype(np.float32):
            raise ProbeError(f"probe() must return float32, got {dtype}")
        if fortran_order:
            raise ProbeError("the array probe() left is not in C order")
        values = rows * INPUT_DIMENSION
        if status.st_size != file.tell() + values * np.dtype(np.float32).itemsize:
            raise ProbeError("the array probe() left is not as long as its shape says")
        array = np.fromfile(file, dtype=np.float32, count=values)

    if array.size != values:
        raise ProbeError("the array probe() left is not as long as its shape says")
    if not np.isfinite(array).all():
        raise ProbeError("probe() returned values that are not finite")
    return array.reshape(rows, INPUT_DIMENSION)


def run_probe(
    source: bytes,
    rows: int,
    seed: int,
    account: str | None = None,
    seconds: float = PROBE_SECONDS,
) -> ProbeCall:
    """One call of probe(rows, numpy.random.default_rng(seed)): the (rows, 784) float32 array it
    returns and how long it took. Raises ProbeError when probe() raises, takes longer than
    `seconds`, or returns anything but a finite float32 array of that shape."""
    owner = None
    become = None
    if account is not None:
        if os.geteuid() != 0:
            raise RuntimeError("running probe() as another account needs root")
        owner = pwd.getpwnam(account)
        become = as_account(owner)

    scratch = Path(tempfile.mkdtemp(prefix="probe-"))
    folder = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        runner = scratch / "run_probe.py"
        entry = scratch / "protocol.py"
        out = scratch / ARRAY_NAME
        runner.write_text(RUNNER)
        entry.write_bytes(source)
        if owner is not None:
            for path in (scratch, runner, entry):
                os.chown(path, owner.pw_uid, owner.pw_gid)
            stop_account(owner)

        # Nothing of this process's environment reaches the protocol.
        environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(scratch),
            "PROBE_LIMITS": f"{FILE_BYTES}:{ADDRESS_SPACE_BYTES}:{PROCESSES}",
            **{name: str(THREADS) for name in THREAD_VARIABLES},
        }
        command = [sys.executable, str(runner), str(entry), str(rows), str(seed), str(out), str(INPUT_DIMENSION)]

        # The process's last words are kept as bytes: they are whatever the protocol printed,
        # and only their end is read.
        killed = 0
        started = time.monotonic()
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                command,
                cwd=scratch,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errors,
                start_new_session=True,
                preexec_fn=become,
            )
            try:
                process.wait(timeout=seconds)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                if owner is not None:
                    killed = stop_account(owner)
            taken = time.monotonic() - started

            size = errors.seek(0, os.SEEK_END)
            errors.seek(max(0, size - 4096))
            tail = errors.read().decode("utf-8", errors="replace")
            last_words = tail.strip()[-ERROR_CHARACTERS:]

        if timed_out:
            raise ProbeError(f"probe() did not return within {seconds:g} s")
        if process.returncode != 0:
            raise ProbeError(f"probe() failed: {last_words}")
        array = read_array(folder, rows)
        return ProbeCall(array=array, seconds=taken, processes_killed=killed)
    finally:
        # The folder is the protocol's to change, so whatever now stands at its path is removed
        # without following a link, and a failure to remove it is not a failure of the grade.
        os.close(folder)
        shutil.rmtree(scratch, ignore_errors=True)
