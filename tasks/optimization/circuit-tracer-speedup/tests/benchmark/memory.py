"""Memory as the grader measures it, sampled from outside the graded process.

On the GPU, the device's used memory as the driver reports it, read through NVML with ctypes (no
extra packages). The parent samples it on a thread while the child works, so a library cannot hide
an allocation by going around PyTorch's allocator. The peak of a window is the highest sample in it
less the memory in use before the child started (the baseline), so it counts everything the graded
process holds: its CUDA context, the model's weights, the library's buffers, whatever allocated
them.

On the host, the resident set (RSS) of the child, sampled on a thread of the parent, so the peak
counts everything the graded process holds in host memory: the model's weights, the Python runtime
and its libraries, and whatever the library allocates or maps and touches, by any means. The
resident sets of the processes the child has running (a JIT's compilers) are added, so memory
cannot be kept out of the count in another process, and so are the bytes the session holds in
files (account.py `HeldFiles`), so it cannot be kept out of the count in a file either. A
process whose first thread has ended reads as holding nothing, and is read from a thread of it
that still runs (account.py `Threads`). This is the CPU session's memory figure, and in the GPU
session it is recorded next to the device's. A cap can be set: the first sample over it kills the
child's process group and is recorded, so a library that would take the whole machine down fails
the memory gate instead.
"""

from __future__ import annotations

import ctypes
import os
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path

from account import MeasuringFault, Threads


class NvmlError(MeasuringFault):
    """The driver's memory counters cannot be read."""


class Sampling:
    """A daemon thread that calls `sample()` every `interval_s`. A sample that raises ends the
    thread, and the error is kept: `check()` raises it as a MeasuringFault, so a peak is never
    read from a sampler that stopped looking."""

    interval_s: float

    def start(self) -> None:
        self._failure: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def sample(self) -> int:
        raise NotImplementedError

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception as error:  # noqa: BLE001  kept, and raised where the peak is read
                self._failure = error
                return
            time.sleep(self.interval_s)

    def check(self) -> None:
        if self._failure is not None:
            problem = f"{type(self._failure).__name__}: {self._failure}"
            raise MeasuringFault(f"the memory sampling stopped: {problem}") from self._failure

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)


class _MemoryInfo(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class DeviceMemory:
    """One GPU's memory counters. Index 0 is the GPU the container was given."""

    def __init__(self, index: int = 0):
        try:
            self.library = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError as error:
            raise NvmlError(f"NVML is not available: {error}") from error
        self._check(self.library.nvmlInit_v2(), "nvmlInit")
        self.handle = ctypes.c_void_p()
        status = self.library.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle))
        self._check(status, "nvmlDeviceGetHandleByIndex")

    def _check(self, status: int, call: str) -> None:
        if status != 0:
            raise NvmlError(f"{call} failed with NVML status {status}")

    def _info(self) -> _MemoryInfo:
        info = _MemoryInfo()
        self._check(
            self.library.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)),
            "nvmlDeviceGetMemoryInfo",
        )
        return info

    def used_bytes(self) -> int:
        return int(self._info().used)

    def total_bytes(self) -> int:
        return int(self._info().total)


class PeakSampler(Sampling):
    """Samples a device's used memory every `interval_s` on a daemon thread. `peak_bytes()` is the
    highest sample since the last `reset()`, less the baseline taken when the sampler started."""

    def __init__(self, device: DeviceMemory, interval_s: float = 0.01):
        self.device = device
        self.interval_s = interval_s
        self.baseline_bytes = device.used_bytes()
        self._highest = self.baseline_bytes
        self._overall = self.baseline_bytes
        self._lock = threading.Lock()
        self.start()

    def sample(self) -> int:
        used = self.device.used_bytes()
        with self._lock:
            self._highest = max(self._highest, used)
            self._overall = max(self._overall, used)
        return used

    def reset(self) -> None:
        """Start a new window at the memory in use now."""
        used = self.device.used_bytes()
        with self._lock:
            self._highest = used

    def peak_bytes(self) -> int:
        """The window's peak above the baseline."""
        self.check()
        self.sample()
        with self._lock:
            return max(0, self._highest - self.baseline_bytes)

    def overall_peak_bytes(self) -> int:
        """The peak above the baseline since the sampler started, across every window."""
        self.check()
        self.sample()
        with self._lock:
            return max(0, self._overall - self.baseline_bytes)


def container_cpus() -> int:
    """The CPUs this container may use: its CPU quota (cgroup v2 cpu.max, or the v1 CFS quota),
    rounded down, when it has one, else the CPUs this process may run on."""
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = None
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    v1_quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    v1_period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    try:
        if cpu_max.is_file():
            limit, period = cpu_max.read_text().split()[:2]
            if limit != "max":
                quota = int(limit) / int(period)
        elif v1_quota.is_file() and v1_period.is_file():
            limit = int(v1_quota.read_text())
            if limit > 0:
                quota = limit / int(v1_period.read_text())
    except (OSError, ValueError):
        quota = None
    if quota is not None:
        return max(1, min(int(allowed or 1), int(quota)))
    return max(1, int(allowed or 1))


class RssSampler(Sampling):
    """Samples one process's RSS every `interval_s` on a daemon thread. `peak_bytes()` is the
    highest sample since the last `reset()`. With `cap_bytes`, a sample over the cap kills the
    process group of `pid` and sets `over_cap_bytes`. With `others`, a sample adds the RSS of the
    processes `others()` returns then (the ones it has started), and with `held_files` the bytes
    that returns (what the account holds in files)."""

    def __init__(
        self,
        pid: int,
        interval_s: float = 0.01,
        cap_bytes: int | None = None,
        others: Callable[[], list[int]] | None = None,
        held_files: Callable[[], int] | None = None,
    ):
        self.pid = pid
        self.others = others
        self.held_files = held_files
        self.interval_s = interval_s
        self.cap_bytes = cap_bytes
        self.over_cap_bytes = 0
        self._threads = Threads()
        self._highest = 0
        self._overall = 0
        self._lock = threading.Lock()
        self.start()

    def used_bytes(self) -> int:
        """The RSS of the process now, with that of the others and the bytes held in files."""
        used = self._threads.resident_bytes(self.pid)
        for other in self.others() if self.others else []:
            used += self._threads.resident_bytes(other)
        if self.held_files:
            used += self.held_files()
        return used

    def sample(self) -> int:
        used = self.used_bytes()
        with self._lock:
            self._highest = max(self._highest, used)
            self._overall = max(self._overall, used)
        if self.cap_bytes and used > self.cap_bytes and not self.over_cap_bytes:
            self.over_cap_bytes = used
            try:
                os.killpg(os.getpgid(self.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        return used

    def reset(self) -> None:
        """Start a new window at the memory in use now."""
        used = self.used_bytes()
        with self._lock:
            self._highest = used

    def peak_bytes(self) -> int:
        """The window's peak."""
        self.check()
        self.sample()
        with self._lock:
            return self._highest

    def overall_peak_bytes(self) -> int:
        """The peak since the sampler started, across every window."""
        self.check()
        self.sample()
        with self._lock:
            return self._overall
