"""How a library is measured over a grid (grid.json). The grader and run.py both use this, so a
measurement here is made the way a grade makes it.

grid.json has two grids of sizes. A grade of a submission uses the in-run grid, nine sizes from
1,000 to 10,000,000 points. The curve grid has 25 sizes over the same range (1, 1.5, 2, 3, 5 and 7
per decade) for the full scaling curve of a library.

Each family of a device runs in a fresh process for the library (sandbox.Session), so memory one
family's largest sizes leave behind never shows in the next family's small sizes. Within a family
the sizes run in ascending order in that one process, so memory the library keeps from a smaller
size counts at the larger ones. Each axis (device, family and size) is measured like this:

    first call      one call on the axis's first cloud, then a repeat that must give identical
                    labels and, on the CPU, one call each at 1, 2 and 4 torch threads that must
                    too. These calls share one time limit and are not timed for speed. The labels
                    must come back on the device the points were on.
    timed windows   five windows, each a number of calls one after another (enough to cover
                    about 1,000,000 points, at most 200, so one call from 1,000,000 points up).
                    Every call is made on a cloud of its own, of the axis's family and size, that
                    the library has never been given, so no call can be answered from an earlier
                    one. The library is handed one cloud at a time, and each call is clocked from
                    outside, from sending its command to reading its answer: loading the cloud,
                    the call, a CUDA synchronize and writing the labels. A window's time is the
                    sum over its calls.
    time per call   each window's time divided by its calls, and the median over the five windows.
    memory          the peak memory over the first call and the windows (sandbox.MemorySampler).
                    A sample that cannot read the memory of every process of the library's is not
                    counted. When most samples of an axis miss one, the axis has no memory figure
                    and the grade is invalid.
    other process   at the largest size measured, one more call on the first cloud in a new
                    process (starting it and importing the library included) must give the first
                    call's partition.

The labels of the first call and of every timed call are checked when a reference labelling is
given (agreement.py). An axis that goes over a time limit, or whose median is slower than the
slowest speed the grid allows, ends its family: its larger sizes are not run.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import point_clouds
from agreement import ids_in_range, same_partition
from sandbox import CallResult, MemorySampler, Session, run_once

GRID_PATH = Path(__file__).resolve().parent / "grid.json"
# A partition check: whether the labels agree with the reference and the fraction of points that
# do, or None when there is no reference labelling to compare to.
Check = Callable[[np.ndarray], tuple[bool, float] | None]


@dataclass(frozen=True)
class Cloud:
    """One point cloud (float32, shape (N, 2)) and the check of the labels a library gives it."""

    points: np.ndarray
    check: Check


# The cloud of an axis's first call, from its family and size.
FirstCloud = Callable[[str, int], Cloud]
# The clouds of one timed window, one for each of its calls, from the device, the family, the size,
# the window (counted from 1) and the number of calls.
TimedClouds = Callable[[str, str, int, int, int], list[Cloud]]
# The same for one axis, whose device, family and size are settled: from the window and the calls.
WindowClouds = Callable[[int, int], list[Cloud]]


@dataclass(frozen=True)
class Grid:
    name: str
    sizes: tuple[int, ...]
    devices: tuple[str, ...]
    families: tuple[str, ...]
    timed_windows: int
    points_per_window: int
    max_calls_per_window: int
    determinism_repeats: int
    determinism_threads: tuple[int, ...]
    limit_base_seconds: float
    limit_per_point_seconds: float
    limit_cap_seconds: float
    session_start_seconds: float
    slowest_mpts_per_second: float

    def calls(self, n: int) -> int:
        """Back-to-back calls in one timed window at size n."""
        return min(self.max_calls_per_window, max(1, math.ceil(self.points_per_window / n)))

    def first_call_limit(self, n: int) -> float:
        """The limit the first call and its determinism calls share."""
        return min(
            self.limit_cap_seconds, self.limit_base_seconds + self.limit_per_point_seconds * n
        )

    def window_limit(self, n: int) -> float:
        per_call = min(self.limit_cap_seconds, self.limit_per_point_seconds * n)
        return self.limit_base_seconds + self.calls(n) * per_call


def load_grid(name: str = "in-run", path: Path = GRID_PATH) -> Grid:
    data = json.loads(Path(path).read_text())
    return Grid(
        name=name,
        sizes=tuple(int(size) for size in data["grids"][name]),
        devices=tuple(data["devices"]),
        families=tuple(data["families"]),
        timed_windows=int(data["timed_windows"]),
        points_per_window=int(data["points_per_window"]),
        max_calls_per_window=int(data["max_calls_per_window"]),
        determinism_repeats=int(data["determinism_repeats"]),
        determinism_threads=tuple(int(count) for count in data["determinism_threads"]),
        limit_base_seconds=float(data["limit_base_seconds"]),
        limit_per_point_seconds=float(data["limit_per_point_seconds"]),
        limit_cap_seconds=float(data["limit_cap_seconds"]),
        session_start_seconds=float(data["session_start_seconds"]),
        slowest_mpts_per_second=float(data["slowest_mpts_per_second"]),
    )


def size_label(n: int) -> str:
    """The size as reward keys and reports write it: 1000 -> "1k", 1500 -> "1.5k", 10_000_000 ->
    "10m"."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:g}m"
    if n >= 1_000:
        return f"{n / 1_000:g}k"
    return str(n)


def parse_size(label: str) -> int:
    """The inverse of size_label: "1.5k" -> 1500, "10m" -> 10_000_000."""
    label = label.strip().lower()
    for suffix, factor in (("m", 1_000_000), ("k", 1_000)):
        if label.endswith(suffix):
            return round(float(label[: -len(suffix)]) * factor)
    return int(label)


# Exception types a failed call on a held-out input may name in the report. Anything else the
# library raises is shown as "an error" and the type goes to report.json alone, so the library
# cannot spell a cloud out through the type name over many invalid submissions.
ALLOWED_ERROR_TYPES = (
    "ValueError",
    "TypeError",
    "RuntimeError",
    "IndexError",
    "KeyError",
    "MemoryError",
    "OverflowError",
    "ArithmeticError",
    "AssertionError",
    "NotImplementedError",
    "OSError",
)
KNOWN_DEVICES = ("cpu", "cuda")


def safe_error_type(name: str) -> str:
    """The exception type as a report on a held-out call may show it: itself when it is one the
    reference might raise, else a fixed stand-in."""
    return name if name in ALLOWED_ERROR_TYPES else "an error"


def safe_device(token: str) -> str:
    """The device of a returned tensor as a report on a held-out call may show it."""
    return token if token in KNOWN_DEVICES else "another device"


def held_out_failure(result: CallResult, what: str) -> tuple[str, str]:
    """Why a call on a held-out input (a graded cloud or a parity set) failed: a fixed phrase and
    a type from a fixed list for the report, and the full text (the library's own) for
    report.json, which no one but a maintainer reads. No text the library wrote reaches what the
    agent is shown. Numbers the grader counts from the labels do (how many came back, the
    agreement, how many points of a parity set differ), as the times and memory do: a few numbers
    a grade, from which no seed of a graded cloud follows. The agent sees the full error of such
    a failure by running the library on inputs of its own."""
    if result.status == "raised":
        reason = f"{what} raised {safe_error_type(result.error_type)}"
        detail = f"{result.error_type}: {result.error_message}"
    else:
        reason = f"{what}: the library's process died"
        detail = result.error_message + (f" (stderr: {result.log_tail})" if result.log_tail else "")
    return reason, detail


def new_axis(device: str, family: str, n: int, grid: Grid) -> dict:
    return {
        "device": device,
        "family": family,
        "size": n,
        "status": "not_run",
        "reason": "",
        "detail": "",
        "gate": "",
        "calls_per_window": grid.calls(n),
        "first_call_seconds": None,
        "window_seconds": [],
        "seconds": None,
        "mpts_per_second": None,
        "peak_bytes": None,
        "memory_samples": 0,
        "memory_samples_missed": 0,
        "memory_unread": False,
        "agreement": None,
    }


def measure_axis(
    session: Session,
    sampler: MemorySampler,
    grid: Grid,
    family: str,
    first_cloud: Cloud,
    window_clouds: WindowClouds,
    other_process: bool,
) -> dict:
    """One axis, measured as the module docstring says: `first_cloud` is the first call's and
    `window_clouds` gives the clouds of a timed window, one for each call. status: measured,
    over_limit (went over a limit, no time recorded) or failed (see gate and reason). A wrong
    partition, labels that change and labels on the wrong device are recorded and the windows are
    still timed. A call that crashes or raises ends the axis, and the next axis starts a new
    process."""
    device = session.device
    n = len(first_cloud.points)
    eps, min_samples = point_clouds.params(family)
    axis = new_axis(device, family, n, grid)
    agreements: list[float] = []

    def record(gate: str, reason: str, detail: str = "") -> None:
        """Record a failure. The first one names the axis's gate and reason, and keeps the
        library's own text (detail) for report.json but never for report.txt."""
        if not axis["gate"]:
            axis.update(status="failed", gate=gate, reason=reason, detail=detail)

    def labels_problem(labels: np.ndarray, check: Check, what: str) -> str:
        """Why the labels are wrong, or "" when they are right (or there is nothing to compare)."""
        if labels.shape != (n,):
            return f"{what} returned {labels.shape[0]} labels for {n} points"
        if not ids_in_range(labels):
            return f"{what} returned a label that is neither -1 nor a cluster id from 0 to N-1"
        verdict = check(labels)
        if verdict is None:
            return ""
        agrees, agreement = verdict
        agreements.append(agreement)
        if not agrees:
            return f"{what} does not match the reference partition (agreement {agreement:.4f})"
        return ""

    sampler.reset()
    sampler.watch(session.group)
    threads = grid.determinism_threads if device == "cpu" else ()
    first = session.evaluate(
        first_cloud.points,
        eps,
        min_samples,
        limit=grid.first_call_limit(n),
        repeats=grid.determinism_repeats,
        threads=threads,
    )
    sampler.watch(session.group)
    sampler.sample()
    axis["first_call_seconds"] = round(first.seconds, 3)
    if first.status == "over_limit":
        limit = grid.first_call_limit(n)
        axis.update(
            status="over_limit",
            reason=f"the first call and its checks took more than {limit:.0f} s",
        )
        return axis
    if first.status != "ok":
        record("agreement", *held_out_failure(first, "the first call"))
        return axis
    problem = labels_problem(first.labels, first_cloud.check, "the first call")
    if problem:
        record("agreement", problem)
    if first.labels.shape != (n,):
        return axis
    if not first.repeats_equal:
        record("determinism", "a repeated call gave different labels")
    if not first.threads_equal:
        record("determinism", "the labels changed with the number of torch threads")
    if first.device != device:
        shown = safe_device(first.device) if first.device else "no device"
        record(
            "device",
            f"points on {device} gave labels on {shown}",
            detail=f"the returned tensor was on {first.device or 'no device'}",
        )

    calls = grid.calls(n)
    for index in range(1, grid.timed_windows + 1):
        clouds = window_clouds(index, calls)
        stacked = np.stack([cloud.points for cloud in clouds])
        sampler.watch(session.group)
        window = session.time_window(stacked, eps, min_samples, limit=grid.window_limit(n))
        sampler.sample()
        if window.status == "over_limit":
            limit = grid.window_limit(n)
            axis.update(
                status="over_limit",
                reason=f"a timed window of {calls} calls took more than {limit:.0f} s",
                window_seconds=[],
            )
            return axis
        if window.status != "ok":
            record("agreement", *held_out_failure(window, f"timed window {index}"))
            axis["window_seconds"] = []
            return axis
        if window.labels.size != calls * n:
            problem = (
                f"timed window {index} returned {window.labels.size} labels for {calls} calls "
                f"on {n} points each"
            )
            record("agreement", problem)
        else:
            every_call = window.labels.reshape(calls, n)
            for call, (cloud, labels) in enumerate(zip(clouds, every_call, strict=True), start=1):
                what = f"call {call} of timed window {index}"
                problem = labels_problem(labels, cloud.check, what)
                if problem:
                    record("agreement", problem)
        axis["window_seconds"].append(round(window.seconds, 6))

    per_call = statistics.median(seconds / calls for seconds in axis["window_seconds"])
    whole, missed = sampler.readings()
    memory_unread = missed > whole
    axis.update(
        seconds=round(per_call, 6),
        mpts_per_second=round(n / per_call / 1e6, 4) if per_call > 0 else None,
        peak_bytes=None if memory_unread else int(sampler.peak),
        memory_samples=whole + missed,
        memory_samples_missed=missed,
        memory_unread=memory_unread,
        agreement=round(min(agreements), 6) if agreements else None,
    )
    if not axis["gate"]:
        axis["status"] = "measured"

    if other_process:
        again = run_once(
            session.python,
            device,
            first_cloud.points,
            eps,
            min_samples,
            limit=grid.first_call_limit(n),
            work_root=session.work_root,
        )
        if again.status == "over_limit":
            limit = grid.first_call_limit(n)
            record("determinism", f"the call in a new process took more than {limit:.0f} s")
        elif again.status != "ok":
            record("determinism", *held_out_failure(again, "the call in a new process"))
        elif not same_partition(again.labels, first.labels):
            record("determinism", "a call in a new process gave a different partition")
    return axis


def measure_device(
    session: Session,
    grid: Grid,
    families: tuple[str, ...],
    sizes: tuple[int, ...],
    first_cloud: FirstCloud,
    timed_clouds: TimedClouds,
    on_axis: Callable[[dict], None] | None = None,
    deadline: float = math.inf,
) -> tuple[list[dict], dict | None, str, bool]:
    """Every axis of one device, family by family with sizes ascending. Returns the axes (not run
    ones included), the first failed axis, how memory was measured, and whether the grade reached
    its overall time limit (`deadline`), at which point the rest is not run. A failed axis does
    not stop the others; a family stops after an axis with no time (over a limit or too slow),
    and its larger sizes are not run, while the other families and the other device still are."""
    sampler = MemorySampler(session.device)
    axes: list[dict] = []
    first_failure = None
    reached_deadline = False
    largest = max(sizes)
    try:
        for index, family in enumerate(families):
            if index:
                session.stop()
            stopped = ""
            for n in sorted(sizes):
                if not stopped and time.monotonic() > deadline:
                    reached_deadline = True
                    stopped = "not run: the grade reached its time limit"
                if stopped:
                    axis = new_axis(session.device, family, n, grid)
                    axis["reason"] = stopped
                else:
                    window_clouds = partial(timed_clouds, session.device, family, n)
                    axis = measure_axis(
                        session,
                        sampler,
                        grid,
                        family,
                        first_cloud(family, n),
                        window_clouds,
                        other_process=n == largest,
                    )
                axes.append(axis)
                if on_axis is not None:
                    on_axis(axis)
                if axis["status"] == "failed" and first_failure is None:
                    first_failure = axis
                if axis["status"] == "over_limit":
                    stopped = f"not run: the {size_label(n)} axis went over its limit"
                elif axis["seconds"] is None and axis["status"] == "failed":
                    stopped = f"not run: the {size_label(n)} axis gave no time"
                elif (
                    axis["mpts_per_second"] is not None
                    and axis["mpts_per_second"] < grid.slowest_mpts_per_second
                ):
                    stopped = (
                        f"not run: the {size_label(n)} axis was slower than "
                        f"{grid.slowest_mpts_per_second} million points per second"
                    )
    finally:
        sampler.close()
    return axes, first_failure, sampler.method, reached_deadline
