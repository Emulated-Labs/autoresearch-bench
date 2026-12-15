"""Measuring a library on one device, as a grade does. One session of the runner child (runner.py)
at a time, with the clock and the memory measure on this side (session.py, memory.py) and every
graph compared with circuit-tracer's (agreement.py):

    load      Qwen3-4B with its transcoders, bf16, through the pinned circuit-tracer (not timed)
    import    the library, after the model is built (not timed, five minutes at most)
    prepare   library.prepare(model), timed and reported on its own
    points    the prompt lengths of the chosen grid (grid.json `grids`: in-run, the one length
              every submission is graded at, or curve, every length), shortest first. At each, six
              prompts of the split: one warm-up call on the first (not timed), then five timed
              calls (grid.json `timed_calls`), one on each of the others, each graph checked
              against circuit-tracer's. A point's time and peak memory are the medians of its five
              timed calls (report.py `point_summary`)

A timed call runs on a prompt the measured process has seen nothing of. The warm-up has a prompt of
its own, each timed call has a prompt of its own, and every timed prompt starts with a token that
starts no other prompt of any split or device, and that is an uncommon piece (`opener_problems`,
checked before anything is measured).
What a graph holds about its first position follows from the first token alone, so this is what
keeps a timed call from being on a prompt that was partly computed before: prompts share no
position but the special token circuit-tracer prepends.

Nothing passes from one session to the next either. Under a grade the measured process runs under
an account of its own (account.py), and before every session and after the last, everything of that
account is killed and every file it owns is removed, on every filesystem it could write to. What
cannot be ended or removed is a fault of the grade (`Cleaner`).

A call's time is clocked by this process, from the moment it gives the measured process the prompt
to the moment it holds what the comparison needs of the graph (the features, the sampled rows, and
every row's and column's sum): attribute_fast, then the reading of the graph in the measured
process, then this process taking what was read. The measured process is asked nothing about a
prompt outside that time, so no work on a prompt can fall outside it, whatever the library does to
the process it runs in. The reading is the same code for every library and for circuit-tracer, and
its share of a call is reported with every call.

A call's peak memory is taken over the same time (`Meter`). On the GPU it is the driver's count of
the memory the measured process holds on the device (NVML, less the memory in use before it
started). On the CPU it is host memory: the resident set of the measured process and of every
process it has running, with the bytes the session holds in files, so memory cannot be moved out of
the count into another process or a file. The GPU session's host memory is measured the same way
and recorded next to the device's, with no limit of its own. Memory a library keeps between calls
counts in every call after. The points of a device have to be measured within its points limit,
which bounds a grade.

A failure does not stop the measuring. A graph that disagrees with circuit-tracer's, in any of a
point's five calls, fails its point, which keeps its time. A failure that ends the session (the
library raises or crashes, a call goes over its limit, the memory goes over the cap, a rule is
broken) fails its point, with no time, and a new session (load, import, prepare) measures the
points after it. A failed prepare leaves the device's remaining points unmeasured. Only a library
that cannot be imported ends the measuring (ImportFailure). A failure of the measuring itself
raises SessionError: the model does not load, the process dies outside the library's code, or
(MeasuringFault) a process, the memory or the files cannot be read, or something of a session
cannot be removed.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from account import (
    WALK_DEPTH,
    Account,
    HeldFiles,
    MeasuringFault,
    Survey,
    clear_files,
    end_processes,
    measured_account,
    model_mount,
)
from loading import MODEL_NAME, TRANSCODERS
from memory import DeviceMemory, NvmlError, PeakSampler, RssSampler, container_cpus
from session import RunnerSession, SessionError, SubmissionFault, Violation

HERE = Path(__file__).resolve().parent
TORCH_DEVICE = {"gpu": "cuda", "cpu": "cpu"}
LOAD_TIMEOUT_SECONDS = 900
IMPORT_TIMEOUT_SECONDS = 300
CLEAR_TIMEOUT_SECONDS = 60
# What a time limit is when the limits are lifted (run.py --no-limits): a week.
NO_LIMIT_SECONDS = 7 * 24 * 3600.0
# The least time the reading of a graph gets when the call before it used up the call limit.
READ_GRACE_SECONDS = 5.0
# The most a graph's extract may take as a file: far above any real one (a few MB), and far below
# what would fill this process's memory.
EXTRACT_LIMIT_BYTES = 2 * 1024**3
WARM_CHUNK_BYTES = 64 * 1024 * 1024
# A network volume reads fastest with many requests in flight.
WARM_THREADS = 32
# GPU memory the CPU session may show on the device before it counts as using the GPU: well under
# the few hundred MB a CUDA context alone takes.
GPU_TOUCH_BYTES = 128 * 1024 * 1024
# The replies that come back while the library's own code runs, and what it was doing then. A
# process that dies while one of them is in flight died in the library.
LIBRARY_STAGES = {
    "IMPORTED": ("build", "importing the library"),
    "PREPARED": ("prepare", "running prepare"),
    "READY": ("build", "releasing the previous graph"),
    "RETURNED": ("build", "running attribute_fast"),
    "SAVED": ("build", "reading the returned graph"),
}


class GateFailure(RuntimeError):
    """A failed gate, with the message the report shows."""

    def __init__(self, gate: str, message: str):
        super().__init__(message)
        self.gate = gate


class ImportFailure(GateFailure):
    """The library cannot be imported, so nothing more can be measured."""


def grid_points(grid: dict, grid_name: str, device: str) -> list[dict]:
    """The device's points in one of the grid's grids (in-run or curve), shortest first."""
    lengths = set(grid["grids"][grid_name][device])
    points = [point for point in grid["devices"][device]["points"] if point["tokens"] in lengths]
    return sorted(points, key=lambda point: point["tokens"])


def missing_inputs(
    grid: dict,
    grid_name: str,
    split: str,
    devices: list[str],
    prompts: dict[str, dict],
    references_dir: Path,
) -> list[str]:
    """The prompts and circuit-tracer graphs a grid asks for that are not there, for a split on
    some devices: each point's warm-up prompt, its timed prompts (the grid's `timed_calls` of
    them) and the graph of each timed one. Measuring cannot start without them."""
    timed_calls = int(grid["timed_calls"])
    missing = []
    for device in devices:
        for point in grid_points(grid, grid_name, device):
            timed = point["prompts"][split]
            if len(timed) != timed_calls:
                missing.append(
                    f"{timed_calls - len(timed)} timed prompts of {device} at {point['tokens']} "
                    f"tokens ({len(timed)} of {timed_calls} are named)"
                )
            for wanted in (point["warmups"][split], *timed):
                if wanted not in prompts:
                    missing.append(f"the prompt {wanted}")
            for prompt_id in timed:
                if not (references_dir / f"{prompt_id}.pt.gz").is_file():
                    missing.append(f"circuit-tracer's graph of {prompt_id}")
    return missing


def opener_problems(prompts: dict[str, dict], floor: int) -> list[str]:
    """What is wrong with how the given prompts start, as readable text, empty when nothing is.
    A timed prompt may share its first token with no other prompt, timed or warm-up, of any
    device and split: the graph of a prompt's first position follows from that token alone. The
    warm-up prompts of one device and split are one passage cut at several lengths, and share
    theirs with each other only. And every first token has to be an uncommon piece, an id of at
    least `floor`: the tokenizer numbers its pieces roughly from the most common to the least, so
    a table of likely first words would not hold it."""
    by_start: dict[int, list[str]] = {}
    for prompt_id, prompt in prompts.items():
        by_start.setdefault(prompt["tokens"][0], []).append(prompt_id)
    problems = []
    for first_token, prompt_ids in sorted(by_start.items()):
        if first_token < floor:
            problems.append(
                f"{prompt_ids[0]} starts with token {first_token}, a piece more common than the "
                f"floor of {floor} allows"
            )
        # <device>-<tokens>-<split>-warmup, and the passage of a warm-up is <device>-<split>.
        parts = [prompt_id.split("-") for prompt_id in prompt_ids]
        passages = {(part[0], part[2]) if part[-1] == "warmup" else tuple(part) for part in parts}
        if len(passages) > 1:
            problems.append(f"{', '.join(sorted(prompt_ids))} start with the same token")
    return problems


def irregular_entries(tree: Path) -> list[str]:
    """The entries of a library's tree that are not a folder or a regular file of its own: a
    symbolic link, a hard link (a second name of a file, which can be a file outside the tree), a
    pipe, a socket or a device. The grader copies the tree for the measured process to read, so
    every entry has to be the library's own content. `.git` is not looked into, since it is not
    copied."""
    found = []
    for folder, folders, files in os.walk(tree):
        folders[:] = sorted(name for name in folders if name != ".git")
        for name in sorted([*folders, *files]):
            path = Path(folder) / name
            status = path.lstat()
            is_folder = stat.S_ISDIR(status.st_mode)
            is_own_file = stat.S_ISREG(status.st_mode) and status.st_nlink == 1
            if not (is_folder or is_own_file):
                found.append(str(path.relative_to(tree)))
    return found


def library_problem(tree: Path, package: str) -> str:
    """Why `tree` is not a library that can be imported as `package`, or "" when it is. The package
    is a folder (or a single module) at the top of the tree or under src/, and the tree holds only
    folders and regular files of its own."""
    if tree.is_symlink() or not tree.is_dir():
        return f"there is no library at {tree}"
    candidates = (
        tree / package / "__init__.py",
        tree / "src" / package / "__init__.py",
        tree / f"{package}.py",
        tree / "src" / f"{package}.py",
    )
    if not any(path.is_file() for path in candidates):
        return (
            f"there is no {package} package in {tree} (a {package}/ folder at the top or in src/)"
        )
    irregular = irregular_entries(tree)
    if irregular:
        return (
            "the library holds entries that are not regular files of its own (symbolic links, "
            f"hard links, pipes or devices), which are not allowed: {', '.join(irregular[:5])}"
        )
    return ""


def warm_page_cache(cache: Path) -> tuple[int, float]:
    """Read every file of the model's two repositories in the model cache once, a few at a time
    (the blobs, not the snapshot links to them), so every timed call measures computation rather
    than the storage under the page cache. The cache can hold other models, and reading those
    would only push this one's files out of memory. Returns bytes and seconds."""
    folders = [cache / f"models--{repo.replace('/', '--')}" for repo in (MODEL_NAME, TRANSCODERS)]
    roots = [folder for folder in folders if folder.is_dir()] or [cache]
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    ]
    started = time.monotonic()

    def read(path: Path) -> int:
        size = 0
        with open(path, "rb", buffering=0) as handle:
            while chunk := handle.read(WARM_CHUNK_BYTES):
                size += len(chunk)
        return size

    with ThreadPoolExecutor(WARM_THREADS) as pool:
        total = sum(pool.map(read, files))
    return total, time.monotonic() - started


def readable_copy(source: Path, scratch: Path) -> Path:
    """The library where the unprivileged child can read it, without its git history."""
    tree = scratch / "src"
    shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git"))
    for path in [tree, *tree.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else path.stat().st_mode | 0o444)
    return tree


class Cleaner:
    """Brings the machine back to nothing of the measured account: `clean()` runs before every
    session and after the last. Under an account of its own, every process of the account is
    killed and every file it owns is removed, wherever it is, and what is left raises LeftBehind
    (a MeasuringFault).
    Without one (a library's author measuring as themselves), the session's work folder is
    emptied. `removed` lists how many entries each cleaning removed, `kills_by_root` counts the
    rounds in which the kill sent as the account did not go out and root killed instead, and
    `too_deep` lists the folders the account left too deep to walk (account.py `walk`), which
    fails the policing gate."""

    def __init__(self, account: Account | None, work: Path, cache: Path):
        self.account = account
        self.work = work
        self.closed = [model_mount(cache)]
        self.survey: Survey | None = None
        self.removed: list[int] = []
        self.kills_by_root = 0
        self.too_deep: list[str] = []

    def clean(self) -> None:
        if self.account is None:
            entries = list(self.work.iterdir())
            for entry in entries:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            self.removed.append(len(entries))
            return
        self.kills_by_root += end_processes(self.account)
        self.survey, removed, too_deep = clear_files(self.account, self.closed, self.survey)
        self.removed.append(removed)
        self.too_deep += too_deep

    def writable_folders(self) -> list[str]:
        """The folders the measured process can keep a file in, as far as this side can tell."""
        if self.account is None or self.survey is None:
            return [str(self.work)]
        return self.survey.writable_folders


class Meter:
    """A session's memory, measured from outside the measured process.

    device   NVML's count of used device memory less the baseline before the child started (the
             CUDA context, the weights and everything the library holds on the GPU)
    host     the resident set of the child and of every process it has running, with the bytes
             the session holds in files: under a grade the rise, since the session started, of
             the bytes in use on the filesystems the child can write (files with a name and
             without one), and otherwise the files under the session's work folder

    The GPU session is graded on the device figure, and its host figure is recorded. The CPU
    session is graded on the host figure, with the child killed at the cap once armed, and its
    device figure must stay where it was, since the CPU session may not use the GPU."""

    def __init__(self, device: str):
        self.on_gpu = device == "gpu"
        self.host: RssSampler | None = None
        self.files: HeldFiles | None = None
        try:
            self.device: PeakSampler | None = PeakSampler(DeviceMemory())
        except NvmlError:
            if self.on_gpu:
                raise
            self.device = None  # no GPU on this machine: nothing to watch

    def watch_files(self, folders: list[str], by_filesystem: bool) -> None:
        """Start counting the bytes held in files (account.py `HeldFiles`). By filesystem, the
        count starts from the level the filesystems are at now: this is called before the
        session's process exists, so everything it writes is above that."""
        self.files = HeldFiles(folders, by_filesystem)

    def attach(self, session: RunnerSession) -> None:
        def started() -> list[int]:
            return session.started

        self.host = RssSampler(session.pid, others=started, held_files=self.files.bytes)

    def arm(self, cap_bytes: int) -> None:
        if not self.on_gpu:
            self.host.cap_bytes = cap_bytes

    def reset(self) -> None:
        if self.device:
            self.device.reset()
        if self.host:
            self.host.reset()

    def peak_bytes(self) -> int:
        """The window's graded peak: the device's on the GPU, the host's on the CPU."""
        return self.device.peak_bytes() if self.on_gpu else self.host.peak_bytes()

    def host_peak_bytes(self) -> int:
        return self.host.peak_bytes() if self.host else 0

    def over_cap(self) -> int:
        return self.host.over_cap_bytes if self.host and not self.on_gpu else 0

    def gpu_bytes(self) -> int:
        """The device memory the CPU session was seen to use (0 in the GPU session)."""
        return self.device.overall_peak_bytes() if self.device and not self.on_gpu else 0

    def close(self) -> None:
        for sampler in (self.host, self.files, self.device):
            if sampler:
                sampler.close()


def library_failure(
    fault: SubmissionFault,
    stage: str | None,
    device: str,
    limits: dict[str, float],
) -> GateFailure | SessionError:
    """What a FAULT from the child means: a failed gate, or the grader's own problem when the
    library was not running (the model failed to load, the GPU was visible to the CPU session)."""
    doing = LIBRARY_STAGES.get(stage or "", ("build", "running the library"))[1]
    if fault.kind == "setup":
        return SessionError(f"{device}: {fault.message}")
    if fault.kind == "oom":
        return GateFailure("memory", f"{device}: out of memory while {doing}: {fault.message}")
    if fault.kind == "timeout":
        if stage == "PREPARED":
            limit = limits["prepare"]
            return GateFailure("prepare", f"{device}: prepare did not finish within {limit:.0f} s")
        if stage in ("RETURNED", "SAVED"):
            limit = limits["call"]
            return GateFailure(
                "time", f"{device}: a call took longer than the limit of {limit:.0f} s"
            )
        if stage == "IMPORTED":
            limit = limits["import"]
            return GateFailure(
                "build", f"{device}: the library did not import within {limit:.0f} s"
            )
        if stage in LIBRARY_STAGES:
            return GateFailure("build", f"{device}: no answer while {doing}: {fault.message}")
        return SessionError(f"{device}: {fault}")
    if fault.kind == "threads":
        return GateFailure("policing", f"{device}: {fault.message}")
    if fault.kind == "graph":
        return GateFailure(
            "build", f"{device}: attribute_fast did not return a graph: {fault.message}"
        )
    gate = LIBRARY_STAGES.get(stage or "", ("build", ""))[0]
    return GateFailure(gate, f"{device}: the library failed while {doing}: {fault.message}")


def session_failure(
    error: Exception,
    session: RunnerSession | None,
    meter: Meter,
    device: str,
    limits: dict[str, float],
    cap_bytes: int,
) -> GateFailure:
    """The failed gate behind an error that ended a session. A failure of the measuring itself
    (not the library's) is raised as SessionError."""
    stage = session.waiting_for if session else None
    if isinstance(error, GateFailure):
        return error
    if isinstance(error, SubmissionFault):
        failure = library_failure(error, stage, device, limits)
        if isinstance(failure, SessionError):
            raise failure
        return failure
    if isinstance(error, Violation):
        return GateFailure("policing", f"{device}: {error}")
    # The child died without a FAULT. Killed at the CPU memory cap by the meter: the memory gate.
    # Died while the library's code ran: the library's failure, killed by the kernel (most likely
    # for host memory) or ended in any other way. Anything else is the grader's problem.
    if meter.over_cap():
        return GateFailure(
            "memory",
            f"{device}: the measured process was stopped at the memory cap of "
            f"{cap_bytes / 1e9:.2f} GB",
        )
    if stage in LIBRARY_STAGES and session is not None:
        gate, doing = LIBRARY_STAGES[stage]
        code = session.returncode
        if code == -9:
            return GateFailure(
                "memory",
                f"{device}: the measured process was killed while {doing}, most likely for "
                "using too much host memory",
            )
        tail = " ".join(session.stderr_tail(600).split())
        return GateFailure(
            gate,
            f"{device}: the measured process exited with code {code} while {doing}. Its output "
            f"ends: {tail}",
        )
    raise error


def new_point(point: dict, split: str) -> dict:
    """A point's record before it is measured. `calls` holds its timed calls as they run, each
    with the prompt it was on."""
    return {
        "tokens": point["tokens"],
        "prompts": list(point["prompts"][split]),
        "warmup_prompt": point["warmups"][split],
        "call_limit_seconds": point["call_limit_seconds"],
        "status": "measured",
        "gate": "",
        "reason": "",
        "warmup_seconds": None,
        "warmup_peak_bytes": None,
        "warmup_host_peak_bytes": None,
        "calls": [],
    }


def fail_point(point: dict, status: str, gate: str, reason: str) -> None:
    """Record a point's failure: the first one names its gate and reason."""
    if point["status"] == "measured":
        point.update(status=status, gate=gate, reason=reason)


def measure_device(
    device: str,
    tree: Path,
    package: str,
    work: Path,
    grid: dict,
    grid_name: str,
    split: str,
    prompts: dict[str, dict],
    references_dir: Path,
    record: dict,
    cache: Path,
    time_limits: bool = True,
) -> None:
    """One device over the points of one grid (in-run or curve) for one split (dev, public or
    private). Fills `record` as it goes: per point its warm-up, its timed call, its status
    (measured, failed or not run) and the gate and reason of a failure, under `failures` what
    failed outside a point (prepare), under `programs_started` the name of every program the
    measured process was seen to start, under `removed_between_sessions` how many entries of
    the measured account each cleaning removed, and under `kills_by_root` in how many rounds of
    ending the account's processes root had to kill them itself. `cache` is the model cache,
    which no cleaning touches. With `time_limits` off, no time limit applies (a library's author
    measuring on a machine slower than the grading one). Raises ImportFailure when the library
    cannot be imported."""
    from agreement import compare, load_reference

    settings = grid["devices"][device]
    threads = int(grid["threads"])
    cap_bytes = int(settings["memory_cap_bytes"])
    prepare_limit = float(settings["prepare_limit_seconds"]) if time_limits else NO_LIMIT_SECONDS
    points_limit = float(settings["points_limit_seconds"]) if time_limits else NO_LIMIT_SECONDS
    import_limit = float(IMPORT_TIMEOUT_SECONDS) if time_limits else NO_LIMIT_SECONDS
    record.update(
        {
            "threads": threads,
            "container_cpus": container_cpus(),
            "grid": grid_name,
            "time_limits": time_limits,
            "sessions": 0,
            "points": [],
            "failures": [],
            "gpu_bytes_seen": 0,
            "programs_started": [],
            "removed_between_sessions": [],
            "kills_by_root": 0,
        }
    )

    account = measured_account()
    cleaner = Cleaner(account, work, cache)

    pending = list(grid_points(grid, grid_name, device))
    points_started: float | None = None

    def points_overdue() -> bool:
        return points_started is not None and time.monotonic() - points_started > points_limit

    def not_run(gate: str, reason: str) -> None:
        """The pending points, recorded as not measured."""
        for point in pending:
            measured = new_point(point, split)
            fail_point(measured, "not run", gate, reason)
            record["points"].append(measured)
        pending.clear()

    def check_memory(meter: Meter, where: str) -> int:
        """The window's peak, after checking it against the cap and the CPU session's GPU use."""
        peak = max(meter.peak_bytes(), meter.over_cap())
        if peak > cap_bytes:
            raise GateFailure(
                "memory",
                f"{device}: {where}: peak memory {peak / 1e9:.2f} GB is over the cap of "
                f"{cap_bytes / 1e9:.2f} GB",
            )
        if meter.gpu_bytes() > GPU_TOUCH_BYTES:
            raise GateFailure(
                "policing",
                f"cpu: {where}: the CPU session used {meter.gpu_bytes() / 1e6:.0f} MB of GPU "
                "memory, and it may not use the GPU",
            )
        return peak

    def call(
        session: RunnerSession,
        meter: Meter,
        tokens: list[int],
        reference: dict,
        limit: float,
        where: str,
    ) -> tuple[dict, dict]:
        """One call on `tokens`, clocked from giving the measured process the prompt to having
        read the graph out of it. Returns the call's seconds (and how they split between
        attribute_fast and the reading), peak memory and logged phases, and what was read of the
        graph. `reference` says what to read (the sampled rows, and the graph's layers and
        positions) and is sent only once attribute_fast has returned."""
        if points_overdue():
            raise GateFailure(
                "time",
                f"{device}: the points took longer than the limit of {points_limit:.0f} s",
            )
        out = work / "extract.pt"
        read_request = {
            "out": str(out),
            "sample_features": reference["sample_features"].tolist(),
            "n_layers": reference["n_layers"],
            "n_pos": reference["n_pos"],
        }
        call_command = f"CALL {json.dumps({'tokens': tokens})}"
        read_command = f"READ {json.dumps(read_request)}"
        session.request("CLEAR", "READY", CLEAR_TIMEOUT_SECONDS)
        meter.reset()
        threads_before = session.thread_count()

        started = time.monotonic()
        reply = session.request(call_command, "RETURNED", limit)
        returned = time.monotonic()
        read_limit = max(READ_GRACE_SECONDS, limit - (returned - started))
        session.request(read_command, "SAVED", read_limit)
        extract_bytes = taken_extract(out, device, where)
        finished = time.monotonic()

        seconds = finished - started
        if seconds > limit:
            raise GateFailure(
                "time",
                f"{device}: {where}: took {seconds:.1f} s, longer than the limit of {limit:.0f} s",
            )
        _, _, torch_peak, logged = (reply.split(" ", 3) + ["0", "{}"])[:4]
        result = {
            "seconds": round(seconds, 3),
            "attribute_seconds": round(returned - started, 3),
            "read_seconds": round(finished - returned, 3),
            "peak_bytes": check_memory(meter, where),
            "host_peak_bytes": meter.host_peak_bytes(),
            "torch_peak_bytes": int(torch_peak),
            "threads_before": threads_before,
            "threads_after": session.thread_count(),
            "phases": {name: round(value, 3) for name, value in json.loads(logged).items()},
        }
        extract = parsed_extract(extract_bytes, device, where)
        return result, extract

    def agreement_of(reference: dict, extract: dict) -> tuple[dict, list[str]]:
        """A graph as it was read against circuit-tracer's: the agreement measures, and the
        thresholds they miss."""
        try:
            measured = compare(reference, extract, grid["tolerances"])
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError, AttributeError) as error:
            problem = f"{type(error).__name__}: {error}"
            raise GateFailure(
                "build", f"{device}: what was read of the graph cannot be compared: {problem}"
            ) from None
        return {
            "features": measured.n_active_reference,
            "graph_features": measured.n_active_graph,
            "sampled_rows": measured.sampled_rows,
            "sampled_rows_missing": measured.sampled_rows_missing,
            "agreement": {name: round(value, 6) for name, value in measured.measures().items()},
        }, measured.failures(grid["thresholds"])

    def measure_point(
        session: RunnerSession,
        meter: Meter,
        point: dict,
        measured: dict,
        given_starts: set[int],
    ) -> None:
        """One point: the warm-up call on the point's warm-up prompt, then a timed call on each of
        its timed prompts in turn, each graph checked. A graph that disagrees fails the point,
        which keeps its time, and the point's other calls still run. Anything else raises and ends
        the session. `given_starts` holds the first token of every prompt the session's process
        has been called with: a timed prompt that starts with one of them, or like another timed
        prompt of the point, would share positions with an earlier call, which is the grid's
        fault."""
        warmup_tokens = prompts[measured["warmup_prompt"]]["tokens"]
        timed = [(prompt_id, prompts[prompt_id]["tokens"]) for prompt_id in measured["prompts"]]
        limit = float(point["call_limit_seconds"]) if time_limits else NO_LIMIT_SECONDS
        earlier = given_starts | {warmup_tokens[0]}
        for prompt_id, tokens in timed:
            if tokens[0] in earlier:
                raise SessionError(
                    f"{device}: the prompt {prompt_id} starts like a prompt this process is given "
                    "before it, so its call would not be timed on a new prompt"
                )
            earlier.add(tokens[0])

        # The warm-up's graph is read like any other and compared with nothing, so it has no
        # sampled rows to ask for.
        first_reference = load_reference(references_dir / f"{timed[0][0]}.pt.gz")
        warmup_reference = {
            "sample_features": first_reference["sample_features"][:0],
            "n_layers": first_reference["n_layers"],
            "n_pos": len(warmup_tokens) + 1,
        }
        where = f"{measured['warmup_prompt']}, the warm-up call"
        warmup, _ = call(session, meter, warmup_tokens, warmup_reference, limit, where)
        given_starts.add(warmup_tokens[0])
        measured["warmup_seconds"] = warmup["seconds"]
        measured["warmup_peak_bytes"] = warmup["peak_bytes"]
        measured["warmup_host_peak_bytes"] = warmup["host_peak_bytes"]

        for number, (prompt_id, tokens) in enumerate(timed, start=1):
            if number == 1:
                reference = first_reference
            else:
                reference = load_reference(references_dir / f"{prompt_id}.pt.gz")
            where = f"{prompt_id}, timed call {number} of {len(timed)}"
            result, extract = call(session, meter, tokens, reference, limit, where)
            given_starts.add(tokens[0])
            agreement, failures = agreement_of(reference, extract)
            del extract
            measured["calls"].append({"prompt": prompt_id, **result, **agreement})
            if failures:
                fail_point(
                    measured,
                    "failed",
                    "agreement",
                    f"{device}: {where}: the graph disagrees with circuit-tracer's "
                    f"({'; '.join(failures)})",
                )

    try:
        while pending:
            if points_overdue():
                limit = f"{points_limit:.0f} s"
                not_run("time", f"{device}: the points took longer than the limit of {limit}")
                break
            cleaner.clean()
            meter = Meter(device)
            meter.watch_files(cleaner.writable_folders(), by_filesystem=account is not None)
            session: RunnerSession | None = None
            stage = "load"
            current: dict | None = None
            given_starts: set[int] = set()
            limits = {"import": import_limit, "prepare": prepare_limit, "call": 0.0}
            try:
                with RunnerSession(
                    python=sys.executable,
                    runner=HERE / "runner.py",
                    source=tree,
                    work=work,
                    device=TORCH_DEVICE[device],
                    threads=threads,
                    account=account,
                    package=package,
                ) as session:
                    record["sessions"] += 1
                    record["kernel_stores_refused"] = session.kernel_stores_refused
                    meter.attach(session)
                    model_request = {"threads": threads}
                    if device == "gpu":
                        model_request["allocator_cap_bytes"] = cap_bytes
                    load_seconds, _ = session.timed(
                        f"MODEL {json.dumps(model_request)}", "LOADED", LOAD_TIMEOUT_SECONDS
                    )
                    record.setdefault("load_seconds", round(load_seconds, 2))
                    record.setdefault("model_bytes", meter.peak_bytes())
                    record.setdefault("model_host_bytes", meter.host_peak_bytes())
                    meter.reset()
                    meter.arm(cap_bytes)

                    stage = "import"
                    import_seconds, _ = session.timed("IMPORT", "IMPORTED", import_limit)
                    record.setdefault("import_seconds", round(import_seconds, 2))
                    check_memory(meter, "importing the library")

                    stage = "prepare"
                    meter.reset()
                    prepare_seconds, _ = session.timed("PREPARE", "PREPARED", prepare_limit)
                    record.setdefault("prepare_seconds", round(prepare_seconds, 3))
                    record.setdefault("prepare_peak_bytes", check_memory(meter, "prepare"))

                    stage = "points"
                    if points_started is None:
                        points_started = time.monotonic()
                    while pending:
                        if points_overdue():
                            break
                        point = pending.pop(0)
                        current = new_point(point, split)
                        record["points"].append(current)
                        limits["call"] = float(point["call_limit_seconds"])
                        measure_point(session, meter, point, current, given_starts)
                        current = None
            except (GateFailure, SubmissionFault, Violation, SessionError) as error:
                if isinstance(error, MeasuringFault):
                    raise
                failure = session_failure(error, session, meter, device, limits, cap_bytes)
                if stage == "import":
                    raise ImportFailure(failure.gate, str(failure)) from None
                if stage == "prepare":
                    record["failures"].append({"gate": failure.gate, "reason": str(failure)})
                    not_run(failure.gate, f"{device}: not measured, since prepare failed")
                elif current is not None:
                    fail_point(current, "failed", failure.gate, str(failure))
                else:
                    raise
            finally:
                record["gpu_bytes_seen"] = max(record["gpu_bytes_seen"], meter.gpu_bytes())
                if session is not None:
                    seen = set(record["programs_started"]) | session.programs_seen
                    record["programs_started"] = sorted(seen)
                    record["kills_by_root"] += session.kills_by_root
                meter.close()
    finally:
        # Nothing of this device's sessions stays for the next device, or after the grade.
        try:
            cleaner.clean()
        finally:
            record["removed_between_sessions"] = cleaner.removed
            record["kills_by_root"] += cleaner.kills_by_root
            if cleaner.too_deep:
                deepest = ", ".join(cleaner.too_deep[:3])
                reason = (
                    f"{device}: the library left folders nested deeper than the grader walks "
                    f"(more than {WALK_DEPTH} levels, or a path longer than the system takes), "
                    f"which were removed: {deepest}"
                )
                record["failures"].append({"gate": "policing", "reason": reason})


def taken_extract(path: Path, device: str, where: str) -> bytes:
    """What the measured process wrote of a graph, taken out of its file, which is then removed.
    A call's clock stops when this returns. The file comes from the process that ran the library,
    which can write in the folder, so it is opened once, without following a link and without
    waiting on a pipe, and only a regular file of a sane size is read. One that cannot be taken is
    the library's failure."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            status = os.fstat(handle.fileno())
            if not stat.S_ISREG(status.st_mode):
                raise ValueError("it is not a regular file")
            if status.st_size > EXTRACT_LIMIT_BYTES:
                raise ValueError(f"it is {status.st_size / 1e9:.1f} GB")
            return handle.read(EXTRACT_LIMIT_BYTES)
    except (OSError, ValueError) as error:
        problem = f"{type(error).__name__}: {error}"
        raise GateFailure(
            "build", f"{device}: {where}: the graph could not be read: {problem}"
        ) from None
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def parsed_extract(data: bytes, device: str, where: str) -> dict:
    """The record in a graph's extract: plain tensors and numbers only. Bytes that hold anything
    else are the library's failure."""
    import torch

    try:
        extract = torch.load(io.BytesIO(data), weights_only=True)
        if not isinstance(extract, dict):
            raise ValueError("it does not hold a record")
    except Exception as error:  # noqa: BLE001  anything unreadable is reported the same way
        problem = f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"
        raise GateFailure(
            "build", f"{device}: {where}: the graph could not be read: {problem}"
        ) from None
    return extract
