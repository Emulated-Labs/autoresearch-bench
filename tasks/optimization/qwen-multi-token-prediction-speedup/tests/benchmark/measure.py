#!/usr/bin/env python3
"""Measure an mtpspec decoder: check its tree, decode every prompt of a pool with it, and write
the verdict. A grade runs this on its two pools of graded prompts (tests/grade.py), and it runs
the same on any pool of prompts with goldens made by engine/goldens.py:

    python3 measure.py --src /app/mtpspec --pool-dir DIR --out verdict.json
                       [--private-pool-dir DIR] [--window 512] [--max-prompts N] [--skip-serial]
    python3 measure.py --src /app/mtpspec --build-only

What it measures, per prompt (one process for the whole pool, a fresh session per prompt, the
submitted decoder, offered depth 8, a 512-token window, the clock held here):
    speed  = emitted tokens / wall seconds          (tokens/s)
    mem    = peak GPU memory in use on the device during that prompt (bytes, through NVML)
    score  = speed x min(1, mem_budget / mem)
A prompt with a token off the model's choice scores at most the serial control's score instead
(serial speed x its memory factor): exactness holds, the prompt gains nothing, and the grade
stays valid. task_score is the geometric mean of the scores over the pool. private_score is the same over
the private pool, which a second process of the decoder decodes, so the two scores share no
timed run and no prompt.

The public pool goes first in every grade and the private pool always last. Both processes are
handed the same environment, home folder and command line. When a process has ended, every
process of its account is killed and everything that account left in the folders it can write
to is removed (engine/session.py), so the private process starts with no file the public one
made. A decoder can still tell which pool it is in: every report lists the public prompts by
name, and a prompt that is not one of them is private. So a decoder can fail on its private run
alone. That scores the private pool 0 and keeps the grade valid (settle_validity), so failing
there cannot keep a submission from counting. What reaches an agent from a private run is whether it passed and how long the grade took.

Checks (one failed check on the build or the public pool and the measurement is not valid, with no
score; on the private pool it scores the private pool 0):
    build     the tree holds source and nothing else (static_scan)
    load      the decoder's process loads it and warms up
    fidelity  every round's ledger adds up, the stream ends where it may and keeps to the
              near-tie budget (engine/fidelity.py). A token off the model's choice does not
              fail it: its prompt falls back to the serial score (`fallbacks` in the verdict)
    budget    every prompt finishes its window inside candidate_budget_s
The verdict's `gates` are the build check and these checks on the public pool. Of the private
pool the verdict's `private` says whether it passed, and keeps how it failed for the record
only: a grade shows an agent that the private prompts failed and nothing about how.

Before the decoder runs, the machine is checked with the starting decoder: its serial decode of
the first prompt has to match the golden token for token, and its time per token has to be
inside serial_band_ms. A machine that fails is not the decoder's fault: no verdict is written,
and the exit status is 75 (EX_TEMPFAIL) for a machine to leave and 1 for any other fault of the
grader.

What a grade shows an agent holds nothing the decoder said in its own words, because the
decoder has seen the prompts (engine/session.py). With MTP_LOCAL_GRADE=1, on the agent's own
machine where nothing is hidden, the decoder's error text is in the messages, a machine
outside serial_band_ms is measured with a warning, and what `submit` leaves out of the tree is
left out here.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "engine"))

from fidelity import FidelityFailure, Reference, check_leg, check_serial_control  # noqa: E402
from pool import PoolPrompt, load_pool, manifest_sha256  # noqa: E402
from session import ChildFault, GPUMemorySampler, LegRecord, RunnerSession, SessionError, close_open_files  # noqa: E402

MODEL_DIR = os.environ.get(
    "AUTORESEARCH_MODEL_PATH",
    "/arx/models/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
)
# The decoder as the agent first gets it. Its serial decode is what every token is judged against.
PRISTINE_SRC = HERE / "starting_decoder" / "src"
CALIBRATION = json.loads((HERE / "calibration.json").read_text())
# The agent's own machine (its image sets this, the grading image never does).
LOCAL = os.environ.get("MTP_LOCAL_GRADE") == "1"

WINDOW_TOKENS = int(CALIBRATION["window_tokens"])
OFFERED_DEPTH = int(CALIBRATION["offered_depth"])
MEM_BUDGET = int(CALIBRATION["mem_budget_bytes"])
CANDIDATE_BUDGET_S = float(CALIBRATION["candidate_budget_s"])
LOAD_TIMEOUT_S = float(CALIBRATION["load_timeout_s"])
WARM_TIMEOUT_S = float(CALIBRATION["warm_timeout_s"])
SERIAL_BAND_MS = tuple(float(edge) for edge in CALIBRATION["serial_band_ms"])
GRADER_TIMEOUT_S = 600.0  # the grader's own processes: a load, a warm-up, a serial decode, a replay
# The streams of a pool that fork from their goldens are replayed by this many processes of the
# starting decoder side by side. Each computes what it would alone, and two models fit the GPU.
REPLAY_WORKERS = 2
WARMUP_TOKENS = 24
# The warm-up decodes a prompt of its own, so that no graded prompt reaches the decoder twice.
WARMUP_SEED = [int(token) for token in json.loads((HERE / "warmup_prompt.json").read_text())["seed"]]

# What `submit` leaves out of a submission (task.toml, artifacts): any file or folder with one
# of these names. On the agent's own machine such an entry is skipped unread, as `submit` would
# skip it. A tree that reaches a grade has none, so there every entry counts.
LEFT_OUT = (".git", "__pycache__", "*.pyc", "*.log", "results.tsv", "*.safetensors", "*.pt", "*.bin", ".pytest_cache")
# A submission is source. These limits keep weights and other data out of it whatever a file is
# called: the tree is small, every file is text, and no stretch of it is denser than source is.
MAX_TREE_BYTES = 256 * 1024
DATA_WINDOW_BYTES = 4096
DATA_WINDOW_STEP = 2048
MAX_PACKED_SHARE = 0.60   # of a window's size, after zlib at level 9
MAX_DIGIT_SHARE = 0.25    # of a window's bytes that are the digits 0 to 9
FORBIDDEN_SUFFIXES = (".so", ".dylib", ".cu", ".cuh", ".cpp", ".cc", ".c", ".ptx", ".cubin", ".metal", ".pyd", ".whl")
FORBIDDEN_SOURCE_PATTERNS = ("import ctypes", "from ctypes", "import cffi", "from cffi", "nvrtc", "jiterator", "cuModuleLoad",
                             "cuLaunchKernel", "cuda.bindings", "cpp_extension", "load_inline", "import triton", "from triton")
GATES = ("build", "load", "fidelity", "budget")
SHOWN_DETAIL_CHARS = 300


class InfraError(RuntimeError):
    """The machine or the grader failed, not the decoder: no verdict. The message is the grader's
    own words, with nothing the decoder said, since a failed grade shows it."""

    exit_status = 1


class VenueRejected(InfraError):
    """The machine is not one a grade may run on. Another one will do."""

    exit_status = 75   # EX_TEMPFAIL


def log(message: str) -> None:
    print(f"GRADE: {message}", flush=True)


# ------------------------------------------------------------------- the tree
def submitted_files(tree: Path) -> tuple[list[Path], str]:
    """The files a submission of this tree holds, sorted by path, and why the tree cannot be
    taken (or ''). A link is refused before anything is read through it: a submission is
    unpacked by root, and a hard link in it can name a file only root may read."""
    files: list[Path] = []
    pending = [tree]
    while pending:
        folder = pending.pop()
        for entry in sorted(os.scandir(folder), key=lambda found: found.name):
            path = Path(entry.path)
            relative = path.relative_to(tree).as_posix()
            status = entry.stat(follow_symlinks=False)
            if LOCAL and any(fnmatch.fnmatch(entry.name, pattern) for pattern in LEFT_OUT):
                continue
            if entry.is_symlink():
                return [], f"{relative} is a symbolic link, which is not allowed"
            if entry.is_dir(follow_symlinks=False):
                pending.append(path)
            elif not entry.is_file(follow_symlinks=False):
                return [], f"{relative} is not a regular file"
            elif status.st_nlink != 1:
                return [], f"{relative} is a hard link, which is not allowed"
            else:
                files.append(path)
    return sorted(files, key=lambda path: path.relative_to(tree).as_posix()), ""


def place_of(texts: list[tuple[str, bytes]], position: int) -> str:
    """The file and line that hold byte `position` of the files joined in order."""
    for name, content in texts:
        if position < len(content):
            line = content[:position].count(b"\n") + 1
            return f"{name}, line {line}"
        position -= len(content)
    raise ValueError("the position is past the last file")


def data_stretch(texts: list[tuple[str, bytes]]) -> str:
    """Where the tree holds data and not source, or ''. The files are joined in path order and
    read in windows of DATA_WINDOW_BYTES. Source packs well and has few digits. Encoded bytes
    (base64, base85) do not pack, and numbers written out (decimal or hex) are mostly digits."""
    joined = b"".join(content for _, content in texts)
    if len(joined) < DATA_WINDOW_BYTES:
        return ""
    last = len(joined) - DATA_WINDOW_BYTES
    starts = sorted({*range(0, last + 1, DATA_WINDOW_STEP), last})

    for start in starts:
        window = joined[start:start + DATA_WINDOW_BYTES]
        packed_share = len(zlib.compress(window, 9)) / len(window)
        digit_share = sum(1 for byte in window if 48 <= byte <= 57) / len(window)
        if packed_share > MAX_PACKED_SHARE:
            measured = f"zlib packs them to {packed_share:.0%} of their size, and the limit is {MAX_PACKED_SHARE:.0%}"
        elif digit_share > MAX_DIGIT_SHARE:
            measured = f"{digit_share:.0%} of them are digits, and the limit is {MAX_DIGIT_SHARE:.0%}"
        else:
            continue
        first = place_of(texts, start)
        last_byte = place_of(texts, start + DATA_WINDOW_BYTES - 1)
        return (f"the tree holds data, not source: of the {DATA_WINDOW_BYTES} bytes from {first} to "
                f"{last_byte} (the files joined in path order), {measured}")
    return ""


def static_scan(tree: Path, files: list[Path]) -> str:
    """Why the tree is not a plain-PyTorch source tree, or ''. A grade takes no weights from a
    submission, and this is what holds that: by what the files hold and how large they are."""
    names = {path: path.relative_to(tree).as_posix() for path in files}
    if "src/mtpspec/__init__.py" not in names.values():
        return "there is no mtpspec package at src/mtpspec: the tree has to keep the package layout"

    total = sum(path.stat().st_size for path in files)
    if total > MAX_TREE_BYTES:
        return f"the tree is {total} bytes, and the limit is {MAX_TREE_BYTES}"
    native = [names[path] for path in files if path.suffix.lower() in FORBIDDEN_SUFFIXES]
    if native:
        return "native code is not allowed (plain PyTorch only): " + ", ".join(native[:8])

    texts: list[tuple[str, bytes]] = []
    for path in files:
        content = path.read_bytes()
        try:
            source = content.decode("utf-8")
        except UnicodeDecodeError:
            return f"{names[path]} is not text (every file has to be UTF-8 text)"
        if "\x00" in source:
            return f"{names[path]} is not text (it has a NUL byte)"
        if path.suffix == ".py":
            for pattern in FORBIDDEN_SOURCE_PATTERNS:
                if pattern in source:
                    return f"{names[path]} has {pattern!r} in it: native code is not allowed (plain PyTorch only)"
        texts.append((names[path], content))
    return data_stretch(texts)


def copy_for_measuring(tree: Path, files: list[Path], work: Path) -> Path:
    """A copy of what a submission of the tree holds, and of nothing else, which is what the
    decoder's process runs from. In a grade the copy is root's, so the decoder's process (nobody)
    can read it and cannot change it."""
    copy = work / "mtpspec"
    copy.mkdir()
    copy.chmod(0o755)
    for path in files:
        target = copy / path.relative_to(tree)
        for parent in reversed(target.relative_to(copy).parents[:-1]):
            (copy / parent).mkdir(exist_ok=True)
            (copy / parent).chmod(0o755)
        shutil.copyfile(path, target)
        target.chmod(0o644)
    return copy


# ---------------------------------------------------------------- the machine
def host_info() -> dict:
    """Recorded, never judged: the CPU and the GPU of this machine. Decoding one token at a time
    is bound by the CPU that launches the GPU's work, so the CPU's kind shows in the speed. What
    is judged is the serial control's time per token (serial_band_ms)."""
    info: dict = {"nproc": os.cpu_count()}
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        fields = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip() for line in lines[:40] if ":" in line}
        flags = fields.get("flags", "").split()
        info.update(
            cpu=fields.get("model name"),
            vendor=fields.get("vendor_id"),
            family=fields.get("cpu family"),
            model=fields.get("model"),
            vaes="vaes" in flags,
            avx512f="avx512f" in flags,
        )
    except OSError:
        pass
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,pcie.link.width.max,pcie.link.width.current", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if query.returncode == 0 and query.stdout.strip():
            info["gpu"] = query.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def vocabulary_size() -> int:
    """How many token ids the model has, from its config. A token id outside them is no token,
    and the replay of the starting decoder is never given one."""
    config = json.loads((Path(MODEL_DIR) / "config.json").read_text())
    size = (config.get("text_config") or config).get("vocab_size")
    if not isinstance(size, int):
        raise InfraError("the model's config.json has no vocab_size")
    return size


# ------------------------------------------------------------------ the decodes
class LegTimeout(RuntimeError):
    """A prompt ran out of its time between two rounds, after `emitted` tokens."""

    def __init__(self, emitted: int) -> None:
        super().__init__(f"out of time after {emitted} tokens")
        self.emitted = emitted


def warm_up(child: RunnerSession, serial: bool, limit_s: float) -> None:
    """The untimed warm-up, so that lazy CUDA, allocator and graph initialisation never lands
    inside a timed window: rounds of every width on throwaway state, then a short decode of the
    warm-up prompt. That prompt is the benchmark's own and is in no pool, so nothing a decoder
    is timed on has reached it before in this process. The whole warm-up has one deadline."""
    deadline = time.monotonic() + limit_s
    child.warm(OFFERED_DEPTH, limit_s)
    child.begin(WARMUP_SEED, max(deadline - time.monotonic(), 0.0))

    emitted = 0
    while emitted < WARMUP_TOKENS:
        reply = child.round(0 if serial else OFFERED_DEPTH, max(deadline - time.monotonic(), 0.0))
        emitted += len(reply.tokens)
        if reply.reached_stop:
            break


def run_leg(
    child: RunnerSession,
    label: str,
    serial: bool,
    seed: list[int],
    window: int,
    budget_s: float,
    memory: GPUMemorySampler,
) -> LegRecord:
    """One timed decode of one prompt in a fresh session. The clock runs here, around the
    protocol calls, from before `begin` to after the round that fills the window, and no call
    may outlast what is left of the prompt's time."""
    leg = LegRecord(label=label)
    leg.head = child.head
    memory.begin_phase(label)
    try:
        deadline = time.monotonic() + budget_s
        started = time.perf_counter()
        child.begin(seed, budget_s)
        while len(leg.emitted) < window:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LegTimeout(len(leg.emitted))
            reply = child.round(0 if serial else OFFERED_DEPTH, remaining)
            leg.rounds.append(reply)
            leg.emitted.extend(reply.tokens)
            if reply.reached_stop:
                break
        leg.wall_s = time.perf_counter() - started
    finally:
        memory.end_phase()
    return leg


@dataclass
class Folders:
    """Where a measurement's children live. Every child gets `home` as its home and working
    folder and `stderr_file(0)` behind its standard error, so no child can tell from either
    which one it is. `logs` is closed to the children's account."""

    home: str
    logs: str

    def stderr_file(self, number: int) -> str:
        """The path behind a child's standard error. Children that run one after another use
        number 0. Only the replays, which run side by side, need more."""
        return f"{self.logs}/stderr-{number}.log"


def serial_control(
    prompt: PoolPrompt,
    golden: dict,
    window: int,
    folders: Folders,
    python: str,
    memory: GPUMemorySampler,
) -> dict:
    """Plain serial decoding of the first prompt with the starting decoder: never scored. It
    has to match the golden token for token (if it does not, the image, the driver or the
    hardware differs from where the goldens were made), and it says how fast this machine
    decodes."""
    session = RunnerSession(
        python=python,
        src=str(PRISTINE_SRC),
        app_root=str(PRISTINE_SRC.parent),
        home=folders.home,
        stderr_file=folders.stderr_file(0),
        model_dir=MODEL_DIR,
        serial=True,
    )
    with session as control:
        started = time.perf_counter()
        control.load(GRADER_TIMEOUT_S)
        loaded = time.perf_counter()
        warm_up(control, serial=True, limit_s=GRADER_TIMEOUT_S)
        warmed = time.perf_counter()
        leg = run_leg(
            control,
            label="serial-control",
            serial=True,
            seed=list(golden["seed"]),
            window=window,
            budget_s=GRADER_TIMEOUT_S,
            memory=memory,
        )
    if leg.emitted != list(golden["tokens"])[: len(leg.emitted)]:
        raise InfraError("the starting decoder's serial decode differs from its reference output on this machine")
    check_serial_control(prompt.name, leg)

    tokens_per_s = len(leg.emitted) / max(leg.wall_s, 1e-9)
    return {
        "prompt": prompt.name,
        "tokens_per_s": round(tokens_per_s, 3),
        "ms_per_token": round(1000.0 / tokens_per_s, 2),
        "wall_s": round(leg.wall_s, 3),
        "emitted": len(leg.emitted),
        "peak_bytes": memory.peaks.get("serial-control") or None,
        "load_s": round(loaded - started, 2),
        "warm_s": round(warmed - loaded, 2),
        "leftovers": len(session.leftovers),
        "stop_s": session.stop_s,
    }


@dataclass
class Failure:
    """One failed check. `shown` is what an agent may read, and `detail` is for the record."""

    gate: str
    shown: str
    detail: str = ""


@dataclass
class PoolRun:
    """What one pool's process of the decoder left: a leg for each prompt it got through, how
    long its load and its warm-up took (recorded, and judged only against their limits), and
    what its account left in the folders it can write to, which was removed, with how long
    the process and everything else of its account took to be gone."""

    legs: dict[str, LegRecord] = field(default_factory=dict)
    head: dict = field(default_factory=dict)
    failures: list[Failure] = field(default_factory=list)
    load_s: float | None = None
    warm_s: float | None = None
    leftovers: list[str] = field(default_factory=list)
    stop_s: float | None = None
    forked: int = 0
    replay_s: float | None = None


def shown_detail(detail: str) -> str:
    """The start of the decoder's own text as one line of printable ASCII."""
    printable = "".join(character if " " <= character <= "~" else " " for character in detail)
    return " ".join(printable.split())[:SHOWN_DETAIL_CHARS]


def decode_pool(
    tree: Path,
    prompts: list[PoolPrompt],
    goldens: dict[str, dict],
    private: bool,
    first: bool,
    window: int,
    folders: Folders,
    python: str,
    memory: GPUMemorySampler,
) -> PoolRun:
    """Load the decoder in a process of its own and decode every prompt of the pool once, each
    in a fresh session. The first failure ends the pool: a process that failed or was killed
    cannot serve the prompts after it.

    A failure's `shown` is for the public pool only (a private failure is never described to
    an agent, see finish). The decoder's own error text is in it on the agent's own machine,
    and for a failed load of the public pool's process, which runs first and so has seen no
    graded prompt and nothing an earlier process of the decoder left."""
    run = PoolRun()
    label = "private" if private else "public"
    session = RunnerSession(
        python=python,
        src=str(tree / "src"),
        app_root=str(tree),
        home=folders.home,
        stderr_file=folders.stderr_file(0),
        model_dir=MODEL_DIR,
        serial=False,
    )
    with session as child:
        try:
            started = time.perf_counter()
            child.load(LOAD_TIMEOUT_S)
            loaded = time.perf_counter()
            warm_up(child, serial=False, limit_s=WARM_TIMEOUT_S)
            run.load_s = round(loaded - started, 2)
            run.warm_s = round(time.perf_counter() - loaded, 2)
        except ChildFault as fault:
            shown = f"the decoder {fault.what}"
            if LOCAL or first:
                shown = f"{shown}: {shown_detail(fault.detail)}"
            run.failures.append(Failure("load", shown, f"{fault.what}: {fault.detail}"))
        finally:
            run.head = child.head

        for prompt in prompts if not run.failures else []:
            try:
                run.legs[prompt.name] = run_leg(
                    child,
                    label=f"{label}-{prompt.name}",
                    serial=False,
                    seed=list(goldens[prompt.name]["seed"]),
                    window=window,
                    budget_s=CANDIDATE_BUDGET_S,
                    memory=memory,
                )
            except LegTimeout as timeout:
                shown = f"{prompt.name} took more than {CANDIDATE_BUDGET_S:.0f} s"
                run.failures.append(Failure("budget", shown, f"{prompt.name}: {timeout}"))
                break
            except ChildFault as fault:
                gate = "budget" if fault.kind == "timeout" else "fidelity"
                shown = f"{prompt.name} took more than {CANDIDATE_BUDGET_S:.0f} s"
                if gate == "fidelity":
                    shown = f"{prompt.name}: the decoder {fault.what}"
                if LOCAL:
                    shown = f"{shown}: {shown_detail(fault.detail)}"
                run.failures.append(Failure(gate, shown, f"{prompt.name}: {fault.what}: {fault.detail}"))
                break
    run.leftovers = session.leftovers
    run.stop_s = session.stop_s
    return run


def replay_streams(
    streams: dict[str, tuple[dict, list[int]]],
    folders: Folders,
    python: str,
) -> dict[str, Reference]:
    """The starting decoder's model teacher-forced over each stream, as {prompt: reference}:
    its top choices at every position, which is what a stream that forks from its golden is
    judged against. `streams` is {prompt: (golden, stream)}.

    Up to REPLAY_WORKERS processes of the grader's own share the streams and run side by side.
    Each replays a stream exactly as it would alone, one token at a time, so the references are
    the same and only the wait is shorter. They run once the pool's process of the decoder has
    ended, so no decoder is on the GPU with them, and they are ended together."""
    names = list(streams)
    references: dict[str, Reference] = {}
    faults: list[Exception] = []
    sessions = [
        RunnerSession(
            python=python,
            src=str(PRISTINE_SRC),
            app_root=str(PRISTINE_SRC.parent),
            home=folders.home,
            stderr_file=folders.stderr_file(number),
            model_dir=MODEL_DIR,
            serial=True,
        )
        for number in range(min(REPLAY_WORKERS, len(names)))
    ]

    def work(number: int) -> None:
        session = sessions[number]
        try:
            session.load(GRADER_TIMEOUT_S)
            for name in names[number::len(sessions)]:
                golden, stream = streams[name]
                record = session.replay(list(golden["seed"]), stream, timeout_s=GRADER_TIMEOUT_S)
                references[name] = Reference.from_replay(
                    stream,
                    record["topk_ids"],
                    record["topk_values"],
                    golden.get("stop_tokens", []),
                    token_values=record.get("token_values"),
                    token_ranks=record.get("token_ranks"),
                )
        except (ChildFault, SessionError) as fault:
            faults.append(fault)

    workers = [threading.Thread(target=work, args=(number,)) for number in range(len(sessions))]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    finally:
        for session in sessions:
            session.close()
    if faults:
        raise faults[0]
    return references


def judge_pool(
    run: PoolRun,
    prompts: list[PoolPrompt],
    goldens: dict[str, dict],
    private: bool,
    window: int,
    vocabulary: int,
    folders: Folders,
    python: str,
    memory: GPUMemorySampler,
    serial_score: float | None,
) -> tuple[list[dict], dict]:
    """Each prompt's speed, memory and score, with its tokens and ledger judged, and the detail
    of each for the record. Failures are added to the run.

    A prompt whose stream holds a token off the model's choice is not a failure: it scores at
    most `serial_score`, as if decoded serially. The model's block verify rounds differently
    for each number of rows, and that alone moves a close argmax by tens of quanta, so such a
    token is not proof of a wrong decoder. Without a serial score (--skip-serial) it fails."""
    label = "private" if private else "public"
    outside = {name for name, leg in run.legs.items() if any(token >= vocabulary for token in leg.emitted)}
    forked = {
        name: (goldens[name], leg.emitted)
        for name, leg in run.legs.items()
        if name not in outside and not Reference.from_golden(goldens[name]).covers(leg.emitted)
    }
    started = time.perf_counter()
    replayed = replay_streams(forked, folders, python)
    run.forked = len(forked)
    run.replay_s = round(time.perf_counter() - started, 2)

    axes: list[dict] = []
    details: dict = {}
    for prompt in prompts:
        golden = goldens[prompt.name]
        axis = {"id": prompt.name, "speed": None, "mem": None, "mem_budget": MEM_BUDGET, "score": 0.0, "ok": True, "msg": "", "fallback": False}
        leg = run.legs.get(prompt.name)
        if leg is None:
            axis.update(ok=False, msg="not measured")
            axes.append(axis)
            continue

        try:
            if prompt.name in outside:
                raise FidelityFailure("a token id is outside the model's vocabulary")
            reference = replayed.get(prompt.name) or Reference.from_golden(golden)
            report = check_leg(
                prompt.name,
                reference,
                leg,
                seed_len=len(golden["seed"]),
                window=window,
                offered_depth=OFFERED_DEPTH,
            )
            fidelity = report.to_dict()
        except FidelityFailure as failure:
            fidelity = {"failed": str(failure)[:500]}
            if failure.exactness and serial_score is not None:
                axis.update(fallback=True, msg=failure.shown)
            else:
                run.failures.append(Failure("fidelity", f"{prompt.name}: {failure.shown}", f"{prompt.name}: {failure}"))
                axis.update(ok=False, msg=failure.shown)

        peak = memory.peaks.get(f"{label}-{prompt.name}") or None
        if peak is None and not LOCAL:
            raise InfraError("NVML gave no GPU memory reading for a prompt")
        speed = len(leg.emitted) / max(leg.wall_s, 1e-9)
        factor = 1.0 if peak is None else min(1.0, MEM_BUDGET / peak)
        score = speed * factor if axis["ok"] else 0.0
        if axis["fallback"]:
            score = min(score, serial_score)
        axis.update(speed=round(speed, 4), mem=peak, score=round(score, 4))
        drafted = sum(reply.accepted + reply.rejected for reply in leg.rounds)
        details[prompt.name] = {
            "wall_s": round(leg.wall_s, 3),
            "emitted": len(leg.emitted),
            "rounds": len(leg.rounds),
            "tokens_per_s": round(speed, 4),
            "peak_bytes": peak,
            "mem_factor": round(factor, 4),
            "forked": prompt.name in forked,
            "fallback": axis["fallback"],
            "fidelity": fidelity,
            "head": run.head,
            "acceptance": round(sum(reply.accepted for reply in leg.rounds) / max(drafted, 1), 4),
        }
        log(f"{label}-{prompt.name}: {speed:.2f} tokens/s, peak {peak}, factor {factor:.3f}, ok={axis['ok']}, fallback={axis['fallback']}")
        axes.append(axis)
    return axes, details


def measure_pool(
    tree: Path,
    prompts: list[PoolPrompt],
    goldens: dict[str, dict],
    private: bool,
    first: bool,
    window: int,
    vocabulary: int,
    folders: Folders,
    python: str,
    memory: GPUMemorySampler,
    serial_score: float | None,
) -> tuple[PoolRun, list[dict], dict]:
    """One pool from start to end: a process of the decoder decodes it, and once that process
    has ended its streams are judged. Returns the run, each prompt's numbers and their detail."""
    run = decode_pool(tree, prompts, goldens, private, first, window, folders, python, memory)
    axes, details = judge_pool(run, prompts, goldens, private, window, vocabulary, folders, python, memory, serial_score)
    return run, axes, details


def settle_validity(verdict: dict) -> None:
    """Set the verdict's validity and scores from its gates and its private pool. A failed check on
    the build or the public pool makes the grade invalid, with no score. A failure on the private
    pool leaves the grade valid and scores the private pool 0: were it invalid, the grade would be
    left out of the choice of a run's result, so a decoder that can tell it is on the private pool
    could fail there to keep a weak submission from counting."""
    verdict["valid"] = all(gate["ok"] for gate in verdict["gates"].values())
    if not verdict["valid"]:
        verdict["task_score"] = 0.0
        verdict["private_score"] = None
    elif verdict["private"] is not None and not verdict["private"]["ok"]:
        verdict["private_score"] = 0.0


def pool_score(axes: list[dict]) -> float:
    """The geometric mean of the prompts' scores, or 0.0 when a prompt has none."""
    scores = [axis["score"] for axis in axes if axis["ok"] and axis["score"] and axis["score"] > 0]
    if not scores or len(scores) != len(axes):
        return 0.0
    return round(math.exp(statistics.fmean(math.log(score) for score in scores)), 4)


def load_prompts(pool_dir: Path, limit: int) -> tuple[list[PoolPrompt], dict[str, dict]]:
    """A pool's prompts (the first `limit` when it is set) and the golden of each."""
    prompts = load_pool(pool_dir / "pool.jsonl")
    if limit:
        prompts = prompts[:limit]
    goldens = {prompt.name: json.loads((pool_dir / "goldens" / f"{prompt.name}.json").read_text()) for prompt in prompts}
    return prompts, goldens


# --------------------------------------------------------------------------- main
def measure(arguments: argparse.Namespace) -> int:
    started = time.time()
    tree = Path(arguments.src).resolve()
    if not tree.is_dir():
        raise InfraError(f"there is no folder {tree}")
    files, reason = submitted_files(tree)
    reason = reason or static_scan(tree, files)
    if arguments.build_only:
        print(f"build: FAILED: {reason}" if reason else f"build: ok ({len(files)} files)")
        return 1 if reason else 0

    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    pool_dir = Path(arguments.pool_dir)
    private_dir = Path(arguments.private_pool_dir) if arguments.private_pool_dir else None
    if not (PRISTINE_SRC / "mtpspec" / "__init__.py").is_file():
        raise InfraError(f"the starting decoder is missing at {PRISTINE_SRC}")
    if not Path(MODEL_DIR).is_dir():
        raise InfraError(f"there is no model folder at {MODEL_DIR}")
    prompts, goldens = load_prompts(pool_dir, arguments.max_prompts)
    private_prompts, private_goldens = load_prompts(private_dir, arguments.max_prompts) if private_dir else ([], {})

    verdict: dict = {
        "valid": False,
        "task_score": 0.0,
        "private_score": None,
        "gates": {},
        "private": None,
        "axes": [],
        "fallbacks": [],
        "private_fallbacks": 0,
        "serial_ms_per_token": None,
        "grade_seconds": 0.0,
        "detail": {
            "pool": pool_dir.name,
            "pool_manifest_sha256": manifest_sha256(pool_dir),
            "window_tokens": arguments.window,
            "offered_depth": OFFERED_DEPTH,
            "mem_budget_bytes": MEM_BUDGET,
            "candidate_budget_s": CANDIDATE_BUDGET_S,
            "model_dir": MODEL_DIR,
            "prompts": [prompt.name for prompt in prompts],
            "private_prompts": len(private_prompts),
            "tree": {"files": len(files), "bytes": sum(path.stat().st_size for path in files)},
        },
    }
    metrics: dict = {"prompts": {}, "private_prompts": {}}

    def finish(failures: list[Failure], private_failures: list[Failure], reached: tuple[str, ...], private_ran: bool) -> int:
        """Write the verdict. `gates` are the build check and the checks on the public pool,
        with what an agent may read of each failure. A check that was not reached is left out.
        Of the private pool the verdict says whether it passed and no more: how it failed is in
        `detail`, which a grade keeps to itself."""
        for gate in GATES:
            failed = [failure for failure in failures if failure.gate == gate]
            if gate in reached:
                verdict["gates"][gate] = {
                    "ok": not failed,
                    "msg": "; ".join(failure.shown for failure in failed)[:1500],
                    "detail": "; ".join(failure.detail for failure in failed)[:3000],
                }
        if private_prompts and not reason:
            verdict["private"] = {
                "ran": private_ran,
                "ok": private_ran and not private_failures,
                "detail": "; ".join(f"{failure.gate}: {failure.detail}" for failure in private_failures)[:3000],
            }
        settle_validity(verdict)
        verdict["grade_seconds"] = round(time.time() - started, 3)
        out.write_text(json.dumps(verdict, indent=1) + "\n")
        out.with_name("perf-metrics.json").write_text(json.dumps(metrics, indent=1, default=str) + "\n")
        checks = ", ".join(f"{name}:{'ok' if gate['ok'] else 'FAIL'}" for name, gate in verdict["gates"].items())
        log(f"valid={verdict['valid']} task_score={verdict['task_score']} private_score={verdict['private_score']} checks={{{checks}}} private={verdict['private']}")
        return 0

    if reason:
        return finish([Failure("build", reason)], [], ("build",), False)

    # -- the machine, checked with the starting decoder before the submitted one runs
    verdict["detail"]["host"] = host_info()
    log(f"host: {verdict['detail']['host']}")
    vocabulary = vocabulary_size()

    memory = GPUMemorySampler()
    verdict["detail"]["memory"] = "the device's peak through NVML" if memory.available else "none"
    if not memory.available:
        if not LOCAL:
            raise InfraError("NVML is not available, so GPU memory cannot be measured")
        log("WARNING: NVML is not available: memory is not measured and the memory factor is 1")

    runs = {False: PoolRun(), True: PoolRun()}
    serial_score = None
    try:
        with tempfile.TemporaryDirectory(prefix="mtpspec-measure-", dir=arguments.work_dir) as work:
            os.chmod(work, 0o755)
            os.mkdir(f"{work}/logs", 0o700)
            folders = Folders(home=f"{work}/home", logs=f"{work}/logs")
            # Whatever any account may write to outside the folders that are cleared after each
            # process would pass from one process to the next.
            verdict["detail"]["closed_to_other_accounts"] = close_open_files()

            if not arguments.skip_serial:
                control = serial_control(prompts[0], goldens[prompts[0].name], arguments.window, folders, arguments.python, memory)
                verdict["detail"]["serial_control"] = control
                verdict["serial_ms_per_token"] = control["ms_per_token"]
                serial_factor = 1.0 if control["peak_bytes"] is None else min(1.0, MEM_BUDGET / control["peak_bytes"])
                serial_score = control["tokens_per_s"] * serial_factor
                log(f"serial control: {control['tokens_per_s']:.2f} tokens/s = {control['ms_per_token']} ms/token")
                low, high = SERIAL_BAND_MS
                if not low <= control["ms_per_token"] <= high:
                    outside = f"serial decoding took {control['ms_per_token']} ms per token here, outside {low} to {high}"
                    if not LOCAL:
                        raise VenueRejected(outside)
                    log(f"WARNING: {outside}: a grade runs on a machine inside that range")

            # -- the submitted decoder: one process for each pool, the public pool first and the
            # private pool last. The private pool is measured only when the public one passed
            # every check.
            copy = copy_for_measuring(tree, files, Path(work))
            pools = {False: (prompts, goldens), True: (private_prompts, private_goldens)}
            order = [False, True] if private_prompts else [False]
            verdict["detail"]["order"] = ["private" if private else "public" for private in order]
            ran = []
            for place, private in enumerate(order):
                if any(runs[earlier].failures for earlier in ran):
                    break
                runs[private], axes, details = measure_pool(copy, *pools[private], private, place == 0, arguments.window, vocabulary, folders, arguments.python, memory, serial_score)
                ran.append(private)
                verdict["private_axes" if private else "axes"] = axes
                fallbacks = [axis["id"] for axis in axes if axis["fallback"]]
                if private:
                    verdict["private_fallbacks"] = len(fallbacks)
                else:
                    verdict["fallbacks"] = fallbacks
                metrics["private_prompts" if private else "prompts"] = details
            verdict["detail"]["processes"] = {
                ("private" if private else "public"): {
                    "load_s": run.load_s,
                    "warm_s": run.warm_s,
                    "leftovers": len(run.leftovers),
                    "stop_s": run.stop_s,
                    "forked": run.forked,
                    "replay_s": run.replay_s,
                }
                for private, run in runs.items()
            }
            metrics["leftovers"] = {("private" if private else "public"): run.leftovers[:40] for private, run in runs.items()}
    except SessionError as fault:
        # A child could not be started as it has to be, or could not be ended for good.
        raise InfraError(f"the grader could not run a process: {fault}") from fault
    except ChildFault as fault:
        # A decoder's faults are caught where it runs. One that gets here is a process of the
        # grader's own (the serial control, a replay).
        log(f"grader process fault: {fault}: {fault.detail}")
        raise InfraError(f"a process of the grader's own (the starting decoder) failed: it {fault.what}") from fault
    finally:
        metrics["memory_peaks"] = dict(memory.peaks)
        memory.close()

    verdict["task_score"] = pool_score(verdict["axes"])
    if "private_axes" in verdict:
        verdict["private_score"] = pool_score(verdict["private_axes"])
    # The load check is reached when the public pool's process ran, and the checks of the
    # decoding when it loaded.
    reached = ["build"]
    if False in ran:
        reached.append("load")
    if False in ran and runs[False].load_s is not None:
        reached += ["fidelity", "budget"]
    return finish(runs[False].failures, runs[True].failures, tuple(reached), True in ran)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="the decoder's tree, as /app/mtpspec")
    parser.add_argument("--out", help="where the verdict goes (perf-metrics.json is written beside it)")
    parser.add_argument("--pool-dir", help="a pool: pool.jsonl and goldens/")
    parser.add_argument("--private-pool-dir", help="a second pool, decoded by a second process and scored apart")
    parser.add_argument("--window", type=int, default=WINDOW_TOKENS)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-prompts", type=int, default=0, help="only the first N prompts of each pool")
    parser.add_argument("--skip-serial", action="store_true", help="skip the serial control")
    parser.add_argument("--build-only", action="store_true", help="run the build check on the tree and stop")
    parser.add_argument(
        "--work-dir",
        help="the folder the working files are made in (default: the system's temporary folder). "
        "A grade names one that is root's alone to change, so the decoder's process cannot move them",
    )
    arguments = parser.parse_args()
    if not arguments.build_only and not (arguments.out and arguments.pool_dir):
        parser.error("--out and --pool-dir are needed unless --build-only is given")

    try:
        return measure(arguments)
    except InfraError as fault:
        reason, status = str(fault), fault.exit_status
    except Exception as fault:  # noqa: BLE001 -- a fault of this file is a failed grade, said safely
        traceback.print_exc()
        line = traceback.extract_tb(fault.__traceback__)[-1].lineno
        reason, status = f"measure.py failed ({type(fault).__name__} at line {line})", 1
    print(f"GRADE INFRA ERROR: {reason}", file=sys.stderr, flush=True)
    if arguments.out:
        Path(arguments.out).write_text(json.dumps({"infra": reason}) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
