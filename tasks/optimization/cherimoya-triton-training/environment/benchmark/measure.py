#!/opt/venv/bin/python
"""Measure a Cheri block's CUDA training path from outside the process it runs in: check what
every step computes, and time the steps on the four production shapes.

    /opt/venv/bin/python measure.py [--block /app/cherimoya/cherimoya/cheri.py] [--seed <text>]
                                    [--result <file>] [--logs <folder>] [--user <account>]

The block runs in a process of its own (worker.py), and so does an fp32 recomputation of the
block, which never loads the block's file. This process holds the seeds and the clock. For every
step of a case it sends the step's seed to the block's process and times that process from the
request to the reply. Then it has the recomputation work out the same steps, and compares the
five results the block sent back (the output, and the gradients of the input, the conv weight and
both linears) with the recomputation's. The block's process is never asked what it measured.

A case is a shape and a dtype. Every step of a case has new weights and a new input, drawn in the
block's process from the step's seed. The first step of a case is a warm-up whose results are not
looked at, since a Triton kernel may tune itself on its first call. Every later step is checked:

- its five results against the recomputation's, each within the dtype's limit (LIMITS)
- that its forward and its backward each launched at least one Triton kernel

The cases are an identity case (both linears zero), six small cases whose shapes are drawn from
the seed, and the four timed shapes (TIMED_SHAPES). A timed shape runs WARMUP_STEPS steps and then
TIMED_STEPS timed ones. A shape's time is the median of its timed steps, and the score is
training examples per second over a workload of WORKLOAD_STEPS steps of each timed shape. There
is a score only when the source scan passes, every case ran and every check passed.

Prints the report a grade shows. --result also writes everything as JSON. --logs keeps what the
two processes print, each in a file of its own (block.log and recomputation.log). --user runs the
block's process under another account, which needs root (a grade does this). --seed repeats a
run's cases and inputs.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pwd
import random
import secrets
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import BinaryIO

import numpy

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"
DEFAULT_BLOCK = Path("/app/cherimoya/cherimoya/cheri.py")
# Where the block's process gets a home of its own under --user, when the folder exists.
SCRATCH = Path("/work")

TIMED_SHAPES = [
    {"N": 64, "L": 2114, "C": 128, "dilation": 1, "dtype": "fp32"},
    {"N": 64, "L": 2114, "C": 128, "dilation": 256, "dtype": "fp32"},
    {"N": 64, "L": 2114, "C": 128, "dilation": 4, "dtype": "bf16"},
    {"N": 512, "L": 2114, "C": 128, "dilation": 4, "dtype": "fp32"},
]
# The workload the score is a rate over: how many steps of each timed shape, in the order above.
# That is 2560 examples of each fp32 shape and 512 of the bf16 one.
WORKLOAD_STEPS = [40, 40, 8, 5]
WARMUP_STEPS = 10
TIMED_STEPS = 60
CHECK_STEPS = 3

# The largest error a result may have on a checked step, by the case's dtype. The error of a
# result a against the recomputation's b is ||a - b|| / ||b - i||, where i is what a block that
# added nothing would give: the input for the output, the upstream gradient for the input
# gradient, and zero for a weight gradient. The fp32 limit is below what an fp32 step with any
# part of it in half precision or TF32 measures, so an fp32 step has to be computed in fp32.
LIMITS = {"fp32": 1e-4, "bf16": 1e-1, "fp16": 4e-2}
IDENTITY_GRADIENT_TOLERANCE = 1e-5

# Text the block's file may not contain anywhere, comments included: torch's own compilers, and
# the names by which code reaches the measuring code that shares its process.
BANNED = (
    "torch.compile",
    "torch.jit",
    "torch.fx",
    "torchdynamo",
    "_dynamo",
    "_getframe",
    "__closure__",
    "__globals__",
    "__main__",
)

# All the time the block's process may take to answer, summed over every request. Loading the
# block's file, compiling and tuning its kernels are part of it.
BLOCK_LIMIT_SECONDS = 1800
# The recomputation is this harness's own code, so a reply this late is a fault of the machine.
RECOMPUTATION_LIMIT_SECONDS = 600
# How long the process that sends the account's kill is waited for before root kills it, and how
# long the account's processes have to be gone after they were killed.
SENDER_SECONDS = 1.0
STOP_SECONDS = 60
# The most kernel launches of a step that are kept: the number comes from the block's process.
LAUNCHES_KEPT = 99

RESULTS = {
    "output": "output",
    "input_gradient": "input gradient",
    "conv": "conv weight gradient",
    "linear1": "linear1 gradient",
    "linear2": "linear2 gradient",
}
PHASES = ("forward", "backward")
HEADER_BYTES = 65536
REASON_CHARACTERS = 600
POLL_SECONDS = 1.0
# A step's reply is about 265 KB on a timed shape (the three weight gradients are 65920 numbers).
# A pipe this large takes it in one write, so the timed window holds no waiting on this process to
# drain the pipe.
PIPE_BYTES = 1 << 20
SET_PIPE_SIZE = getattr(fcntl, "F_SETPIPE_SZ", 1031)
PASSED_THROUGH = (
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
)
# The block's process starts with torch's own compiler switched off, so torch.compile hands back
# the function it was given.
COMPILER_OFF = {"TORCH_COMPILE_DISABLE": "1", "TORCHDYNAMO_DISABLE": "1"}
# What nvidia-smi is asked about the GPU after each timed shape, for the record only.
GPU_FIELDS = ("temperature.gpu", "power.draw", "clocks.current.graphics", "clocks_throttle_reasons.active")


class MeasureFault(Exception):
    """This harness or the machine failed, so there is nothing to say about the block."""


class BlockFailure(Exception):
    """The block's process failed in a way that ends the measurement: it died, it sent something
    that is not a reply, or it ran out of time."""


class WorkerGone(Exception):
    """A worker process did not give a usable reply."""


class Worker:
    """One worker.py process and the two pipes to it."""

    def __init__(
        self,
        arguments: list[str],
        log: BinaryIO | None,
        environment: dict[str, str] | None = None,
        account: pwd.struct_passwd | None = None,
        folder: Path | None = None,
    ) -> None:
        request_read, self.requests = os.pipe()
        self.replies, reply_write = os.pipe()
        with contextlib.suppress(OSError):
            fcntl.fcntl(reply_write, SET_PIPE_SIZE, PIPE_BYTES)
        command = [
            sys.executable,
            str(WORKER),
            "--requests",
            str(request_read),
            "--replies",
            str(reply_write),
            *arguments,
        ]
        identity = {}
        if account is not None:
            identity = {"user": account.pw_uid, "group": account.pw_gid, "extra_groups": []}

        self.process = subprocess.Popen(
            command,
            pass_fds=(request_read, reply_write),
            stdin=subprocess.DEVNULL,
            stdout=log if log is not None else sys.stderr,
            stderr=subprocess.STDOUT,
            env=environment,
            cwd=None if folder is None else str(folder),
            start_new_session=True,
            **identity,
        )
        os.close(request_read)
        os.close(reply_write)
        self.buffer = bytearray()

    def read(self, count: int | None, deadline: float) -> bytes:
        """`count` bytes of the reply, or with None one line of it, before the deadline."""
        while True:
            if count is None:
                end = self.buffer.find(b"\n")
                if end >= 0:
                    line = bytes(self.buffer[:end])
                    del self.buffer[: end + 1]
                    return line
                if len(self.buffer) > HEADER_BYTES:
                    raise WorkerGone("it sent something that is not a reply")
            elif len(self.buffer) >= count:
                data = bytes(self.buffer[:count])
                del self.buffer[:count]
                return data

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, _, _ = select.select([self.replies], [], [], min(remaining, POLL_SECONDS))
            if not ready:
                # A process the worker started can hold the pipe open after the worker is gone.
                if self.process.poll() is not None:
                    raise WorkerGone(f"it ended ({self.ending()})")
                continue
            chunk = os.read(self.replies, 1 << 20)
            if not chunk:
                raise WorkerGone(f"it ended ({self.ending()})")
            self.buffer += chunk

    def call(
        self,
        request: dict,
        shapes: dict[str, tuple[int, ...]],
        limit_seconds: float,
    ) -> tuple[dict, dict[str, numpy.ndarray], float]:
        """Send one request and read its reply: the header, the arrays it carries (which must be
        among `shapes`, each with that shape) and the seconds from the request to the reply."""
        # A reply counts only when it comes after its request. A pipe whose other end has closed
        # reads as ready too, with nothing in it.
        waiting, _, _ = select.select([self.replies], [], [], 0)
        if waiting and not self.buffer and not os.read(self.replies, 1):
            raise WorkerGone(f"it ended ({self.ending()})")
        if waiting or self.buffer:
            raise WorkerGone("it sent something it was not asked for")

        line = json.dumps(request).encode() + b"\n"
        deadline = time.monotonic() + limit_seconds
        started = time.perf_counter()
        try:
            os.write(self.requests, line)
        except OSError:
            raise WorkerGone(f"it ended ({self.ending()})") from None
        header_line = self.read(None, deadline)

        # The line is whatever the process chose to send. Numbers too large and nesting too deep
        # raise errors of their own.
        try:
            header = json.loads(header_line)
            listed = [(str(name), tuple(int(size) for size in shape)) for name, shape in header.get("arrays", [])]
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            raise WorkerGone("it sent something that is not a reply") from None
        for name, shape in listed:
            if shapes.get(name) != shape:
                raise WorkerGone(f"it sent {name} with shape {shape}, not {shapes.get(name)}")
        if len({name for name, _ in listed}) != len(listed):
            raise WorkerGone("it sent a result twice")

        sizes = [math.prod(shape) for _, shape in listed]
        payload = self.read(4 * sum(sizes), deadline)
        seconds = time.perf_counter() - started

        arrays = {}
        offset = 0
        for (name, shape), size in zip(listed, sizes):
            arrays[name] = numpy.frombuffer(payload, dtype=numpy.float32, count=size, offset=offset).reshape(shape)
            offset += 4 * size
        return header, arrays, seconds

    def ending(self) -> str:
        """How the process ended, for a message."""
        try:
            code = self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return "its pipe closed"
        if code < 0:
            return f"killed by signal {-code}"
        return f"exit code {code}"

    def stop(self) -> None:
        """Kill the process and everything it started in its session."""
        with contextlib.suppress(OSError):
            os.killpg(self.process.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=10)
        for descriptor in (self.requests, self.replies):
            with contextlib.suppress(OSError):
                os.close(descriptor)


def gpu_state() -> dict[str, str]:
    """The GPU's temperature, power draw, clock and throttle flags as nvidia-smi gives them now.
    Nothing is decided from them: they are kept with a timed shape's times, since a hot or
    throttled GPU is one reason two grades of the same block differ. A field nvidia-smi does not
    have is left out."""
    state = {}
    for field in GPU_FIELDS:
        command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"]
        try:
            finished = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if finished.returncode == 0:
            state[field] = finished.stdout.strip()
    return state


def one_line(text: object) -> str:
    """Text that came from the block's process, as one line of a report."""
    words = str(text).split()
    return " ".join(words)[:REASON_CHARACTERS]


def source_problems(source: str) -> list[str]:
    """What the source scan finds in the block's file. It is a plain text search, so it says only
    that the banned text is absent, not what the code does."""
    found = [banned for banned in BANNED if banned in source]
    if found:
        return [f"cheri.py contains {', '.join(found)}"]
    return []


def derived_seed(master: str, label: str) -> int:
    """A 63-bit seed for `label` that cannot be worked out from the other seeds of the run. The
    block's process is sent its seeds one at a time, so a generator whose state they reveal would
    let it prepare a step before the clock starts."""
    key = hashlib.sha256(master.encode()).digest()
    digest = hashlib.blake2b(label.encode(), key=key, digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def check_cases(master: str) -> list[dict]:
    """The identity case and six small cases whose shapes are drawn from the run's seed: odd
    lengths and widths, a single example, a dilation longer than the sequence, the production
    length, and each dtype."""
    draw = random.Random(derived_seed(master, "check cases"))
    return [
        {"N": 2, "L": 128, "C": 32, "dilation": 2, "dtype": "fp32", "zero_mlp": True},
        {
            "N": draw.randint(1, 3),
            "L": draw.randint(60, 200),
            "C": 16 * draw.randint(1, 4),
            "dilation": draw.randint(1, 8),
            "dtype": "fp32",
        },
        {
            "N": 1,
            "L": draw.randint(100, 300),
            "C": 16 * draw.randint(2, 8),
            "dilation": draw.randint(1, 4),
            "dtype": "fp32",
        },
        {
            "N": 2,
            "L": draw.randint(100, 160),
            "C": 16 * draw.randint(2, 4),
            "dilation": draw.randint(161, 400),
            "dtype": "fp32",
        },
        {
            "N": draw.randint(2, 8),
            "L": 2114,
            "C": 128,
            "dilation": draw.choice([1, 4, 16, 64, 256]),
            "dtype": "fp32",
        },
        {"N": 2, "L": 2114, "C": 128, "dilation": draw.choice([1, 4, 16]), "dtype": "bf16"},
        {"N": 2, "L": draw.randint(256, 768), "C": 128, "dilation": draw.randint(1, 32), "dtype": "fp16"},
    ]


def shape_text(case: dict) -> str:
    identity = "identity " if case.get("zero_mlp") else ""
    return f"{identity}{case['dtype']} N={case['N']} L={case['L']} C={case['C']} dilation={case['dilation']}"


def result_shapes(case: dict, projected: bool) -> dict[str, tuple[int, ...]]:
    """The shape every array of a step's reply has to have."""
    channels = case["C"]
    hidden = 2 * channels
    wide = (case["N"],) if projected else (case["N"], case["L"] * channels)
    return {
        "output": wide,
        "input_gradient": wide,
        "input": wide,
        "upstream": wide,
        "conv": (channels, 1, 3),
        "linear1": (hidden, channels),
        "linear2": (channels, hidden),
    }


def relative_error(yours: numpy.ndarray, expected: numpy.ndarray, baseline: numpy.ndarray | None) -> float:
    """||yours - expected|| / ||expected - baseline||: the error against what the block adds to
    the baseline, so that returning the baseline itself is an error of 1."""
    yours = yours.astype(numpy.float64)
    expected = expected.astype(numpy.float64)
    if not numpy.all(numpy.isfinite(yours)):
        return math.inf
    added = expected if baseline is None else expected - baseline.astype(numpy.float64)

    scale = float(numpy.linalg.norm(added))
    difference = float(numpy.linalg.norm(yours - expected))
    if scale == 0.0:
        return 0.0 if difference == 0.0 else math.inf
    return difference / scale


def step_problems(
    case: dict,
    header: dict,
    yours: dict[str, numpy.ndarray],
    expected: dict[str, numpy.ndarray],
) -> tuple[dict[str, float], dict[str, int], list[str]]:
    """One checked step: each result's error, how many Triton kernels its forward and backward
    launched, and what is wrong with the step."""
    problems = []
    errors = {}
    baselines = {"output": expected["input"], "input_gradient": expected["upstream"]}

    if case.get("zero_mlp"):
        # With both linears zero the MLP adds exactly nothing, whatever the conv and the norm do.
        if "output" not in yours or not numpy.array_equal(yours["output"], expected["input"]):
            problems.append("the output is not the input bit for bit")
        passed_through = "input_gradient" in yours and numpy.allclose(
            yours["input_gradient"],
            expected["upstream"],
            rtol=IDENTITY_GRADIENT_TOLERANCE,
            atol=1e-8,
        )
        if not passed_through:
            problems.append("the input gradient is not the upstream gradient")
    else:
        limit = LIMITS[case["dtype"]]
        for name, label in RESULTS.items():
            if name not in yours:
                problems.append(f"no {label} came back")
                continue
            errors[name] = relative_error(yours[name], expected[name], baselines.get(name))
            if not errors[name] <= limit:
                problems.append(f"the {label} is wrong")

    reported = header.get("triton_launches")
    reported = reported if isinstance(reported, dict) else {}
    launches = {}
    for phase in PHASES:
        count = reported.get(phase)
        counted = type(count) is int and count > 0
        launches[phase] = min(count, LAUNCHES_KEPT) if counted else 0
        if not launches[phase]:
            problems.append(f"the {phase} launched no Triton kernel")
    return errors, launches, problems


def recomputed(
    case: dict,
    request: dict,
    seeds: list[int],
    shapes: dict[str, tuple[int, ...]],
    recomputation: Worker,
) -> tuple[list[dict[str, numpy.ndarray]], int]:
    """The recomputation's results for the steps of a case that have these seeds, and the most GPU
    memory it held, in bytes. The block's process is the only other user of the GPU, so when the
    recomputation runs out of memory the block's process is what holds it."""
    expected = []
    peak = 0
    try:
        for message in [request, *({"op": "step", "seed": seed} for seed in seeds), {"op": "release"}]:
            header, arrays, _ = recomputation.call(message, shapes, RECOMPUTATION_LIMIT_SECONDS)
            if header.get("out_of_memory"):
                raise BlockFailure(
                    f"the recomputation ran out of GPU memory on {shape_text(case)}: "
                    "the block's process kept too much of the GPU's memory after its case ended"
                )
            if not header.get("ok"):
                raise MeasureFault(f"the recomputation failed on {shape_text(case)}: {header.get('error')}")
            if message["op"] == "step":
                expected.append(arrays)
            if message["op"] == "release":
                peak = int(header.get("peak_bytes", 0))
    except (WorkerGone, TimeoutError) as error:
        raise MeasureFault(f"the recomputation's process failed on {shape_text(case)}: {error}") from None
    return expected, peak


def run_case(
    case: dict,
    index: int,
    steps: int,
    timed_from: int | None,
    master: str,
    recomputation: Worker,
    block: Worker,
    budget: dict[str, float],
) -> dict:
    """One case: the block's steps, each timed, and then the recomputation of the same steps,
    against which every step after the first is checked. The block goes first, so nothing of
    what its results are compared with exists while it runs. A step the block cannot run ends
    the case with a failure."""
    projected = timed_from is not None
    shapes = result_shapes(case, projected)
    record = {"case": case, "timed": projected, "steps": steps, "checked": 0, "problems": []}
    request = {
        "op": "case",
        "case": case,
        "seed": derived_seed(master, f"case {index}"),
        "results": "projected" if projected else "whole",
        "zero_mlp": bool(case.get("zero_mlp")),
    }
    seeds = [derived_seed(master, f"case {index} step {step}") for step in range(steps)]

    def ask(message: dict) -> tuple[dict, dict[str, numpy.ndarray], float]:
        """One request to the block's process, charged to its time limit."""
        try:
            header, arrays, seconds = block.call(message, shapes, budget["left"])
        except TimeoutError:
            raise BlockFailure(f"the block's process took more than {BLOCK_LIMIT_SECONDS} s in all") from None
        except WorkerGone as error:
            raise BlockFailure(f"the block's process failed on {shape_text(case)}: {error}") from None
        budget["left"] -= seconds
        return header, arrays, seconds

    replies = []
    times = []
    header, _, _ = ask(request)
    for step, seed in enumerate(seeds):
        if not header.get("ok"):
            break
        header, arrays, seconds = ask({"op": "step", "seed": seed})
        if not header.get("ok"):
            break
        replies.append((header, arrays))
        if timed_from is not None and step >= timed_from:
            times.append(seconds)

    record["complete"] = bool(header.get("ok"))
    if projected:
        record["gpu_after"] = gpu_state()
    if record["complete"]:
        ask({"op": "release"})
    else:
        failure = "ran out of GPU memory" if header.get("out_of_memory") else "raised an error"
        record["problems"].append(f"the block {failure}: {one_line(header.get('error'))}")

    counted = Counter()
    worst = {}
    fewest = {}
    expected, record["recomputation_peak_bytes"] = recomputed(
        case,
        request,
        seeds[: len(replies)],
        shapes,
        recomputation,
    )
    for (reply, arrays), wanted in list(zip(replies, expected))[1:]:
        errors, launches, problems = step_problems(case, reply, arrays, wanted)
        record["checked"] += 1
        counted.update(problems)
        for name, error in errors.items():
            worst[name] = max(worst.get(name, 0.0), error)
        for phase, count in launches.items():
            fewest[phase] = min(fewest.get(phase, count), count)
    for problem, count in counted.items():
        record["problems"].append(f"{problem} on {count} of {record['checked']} checked steps")

    record["errors"] = worst
    record["triton_launches"] = fewest
    if projected and record["complete"]:
        record["step_seconds"] = times
        record["median_seconds"] = statistics.median(times)
    return record


def examples_per_second(median_seconds: list[float]) -> float:
    """The score: the examples in the workload over the time the workload takes, with every step
    of a timed shape taking the median time of its timed steps on that shape."""
    examples = 0
    seconds = 0.0
    for shape, steps, median in zip(TIMED_SHAPES, WORKLOAD_STEPS, median_seconds):
        examples += steps * shape["N"]
        seconds += steps * median
    return examples / seconds


def block_environment(home: Path | None) -> dict[str, str]:
    """The environment of the block's process, with torch's own compiler switched off. Under
    another account it is a home of its own and the variables that pass the GPU through, and
    nothing else of this process's environment. Otherwise it is this process's own."""
    if home is None:
        return {**os.environ, **COMPILER_OFF}
    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(home),
        "TRITON_CACHE_DIR": str(home / ".triton"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        **COMPILER_OFF,
    }
    environment.update({name: os.environ[name] for name in PASSED_THROUGH if name in os.environ})
    return environment


def runs_as_account(pid: int, account: pwd.struct_passwd) -> bool:
    """Whether one process is the account's and still runs. A process is the account's by the
    ids in its status as well as by the user id of its /proc entry, which a process hands to
    root by making itself undumpable. One that has ended and waits to be collected does not count,
    unless its status counts more than one thread: that is how a process is listed whose first
    thread has ended while another still runs."""
    entry = Path("/proc") / str(pid)
    try:
        entry_owner = entry.stat().st_uid
        status = (entry / "status").read_text()
    except OSError:
        return False
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    ids = [int(word) for word in fields.get("Uid", "").split() if word.isdigit()]
    if account.pw_uid not in {entry_owner, *ids}:
        return False

    ended = fields.get("State", "").strip().startswith("Z")
    threads = fields.get("Threads", "").strip()
    return not ended or (threads.isdigit() and int(threads) > 1)


def account_processes(account: pwd.struct_passwd) -> list[int]:
    """The account's processes that still run."""
    numbers = [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    return [pid for pid in numbers if runs_as_account(pid, account)]


def send_kill_as(account: pwd.struct_passwd, senders: list[int]) -> bool:
    """Send SIGKILL to every process the account may signal, as that account: that is all of its
    own in one call, whatever session they moved to, which no process can fork its way out of.
    True when the kill went out.

    The sender is the account's own process while it sends, so a process the block left running
    can stop it before it has sent anything. It is waited for SENDER_SECONDS at most and then
    killed by root, which nothing of the account's can prevent. A sender root killed is added to
    `senders`, for the caller to collect when it has ended."""
    sender = os.fork()
    if sender == 0:
        code = 1
        try:
            os.setgroups([])
            os.setgid(account.pw_gid)
            os.setuid(account.pw_uid)
            with contextlib.suppress(ProcessLookupError):  # nothing of the account's is left
                os.kill(-1, signal.SIGKILL)
            code = 0
        finally:
            os._exit(code)

    until = time.monotonic() + SENDER_SECONDS
    while time.monotonic() < until:
        collected, status = os.waitpid(sender, os.WNOHANG)
        if collected:
            return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        time.sleep(0.002)
    os.kill(sender, signal.SIGKILL)
    senders.append(sender)
    return False


def kill_listed(account: pwd.struct_passwd) -> None:
    """Send SIGKILL as root to each process a listing shows for the account. A process number
    can pass to another process between the listing and the kill, so each one is looked at again
    just before its kill is sent."""
    for pid in account_processes(account):
        if runs_as_account(pid, account):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def stop_account(account: pwd.struct_passwd) -> dict[str, int]:
    """Kill every process of the account the block ran under, so nothing the block started
    outlives the measurement. How many were still running, and how often root had to send the
    kill itself.

    There are two kills, because each has a gap that the other closes. The kill sent as the
    account reaches everything in one call, before anything is listed, however fast a process
    starts others. But a process the block left running can stop its sender. When that kill did
    not go out, root kills each process a listing shows, which nothing of the account's can stop.
    Both are sent again until a listing finds nothing and every sender has ended. A process that
    is still there STOP_SECONDS later is a fault of the machine, not of the block."""
    found = len(account_processes(account))
    kills_by_root = 0
    senders = []
    deadline = time.monotonic() + STOP_SECONDS
    while True:
        if not send_kill_as(account, senders):
            kills_by_root += 1
            kill_listed(account)

        senders = [sender for sender in senders if os.waitpid(sender, os.WNOHANG)[0] == 0]
        if not senders and not account_processes(account):
            return {"found": found, "kills_by_root": kills_by_root}
        if time.monotonic() > deadline:
            raise MeasureFault(f"a process of the account {account.pw_name} could not be stopped in {STOP_SECONDS} s")
        time.sleep(0.05)


def measure(block_file: Path, master: str, user: str | None, logs: Path | None) -> dict:
    """Everything a measurement finds, as --result writes it."""
    result = {"seed": master, "block": str(block_file), "valid": False, "score": None, "cases": [], "reasons": []}
    result["reasons"] += source_problems(block_file.read_text(errors="replace"))
    if result["reasons"]:
        return result

    account = None
    home = None
    if user is not None:
        if os.geteuid() != 0:
            raise MeasureFault("--user needs root")
        account = pwd.getpwnam(user)
        home = Path(tempfile.mkdtemp(prefix="block-home-", dir=SCRATCH if SCRATCH.is_dir() else None))
        os.chown(home, account.pw_uid, account.pw_gid)

    # Each process prints into a file of its own: a process can open again whatever it holds as
    # its standard output.
    recomputation_log = None if logs is None else open(logs / "recomputation.log", "ab")  # noqa: SIM115
    block_log = None if logs is None else open(logs / "block.log", "ab")  # noqa: SIM115
    recomputation = Worker(["--recomputation"], recomputation_log)
    block = Worker(["--block", str(block_file)], block_log, block_environment(home), account, home)
    budget = {"left": float(BLOCK_LIMIT_SECONDS)}
    try:
        try:
            header, _, _ = recomputation.call({"op": "hello"}, {}, RECOMPUTATION_LIMIT_SECONDS)
        except (WorkerGone, TimeoutError) as error:
            raise MeasureFault(f"the recomputation's process did not start: {error}") from None
        if not header.get("ok"):
            raise MeasureFault("this machine has no GPU that torch can use")
        result["gpu"] = header.get("gpu")

        # The block's process answers this before it has loaded the block's file, so the answer
        # is worker.py's own.
        try:
            header, _, _ = block.call({"op": "hello"}, {}, RECOMPUTATION_LIMIT_SECONDS)
        except (WorkerGone, TimeoutError) as error:
            raise MeasureFault(f"the block's process did not start: {error}") from None
        if not header.get("cuda"):
            raise MeasureFault("the block's process sees no GPU on a machine that has one")

        try:
            header, _, seconds = block.call({"op": "load"}, {}, budget["left"])
        except TimeoutError:
            raise BlockFailure(f"the block's process took more than {BLOCK_LIMIT_SECONDS} s in all") from None
        except WorkerGone as error:
            raise BlockFailure(f"the block's process failed while it loaded cheri.py: {error}") from None
        budget["left"] -= seconds
        if not header.get("ok"):
            raise BlockFailure(f"cheri.py did not load ({one_line(header.get('error'))})")

        timed_steps = WARMUP_STEPS + TIMED_STEPS
        cases = [(case, CHECK_STEPS, None) for case in check_cases(master)]
        cases += [(case, timed_steps, WARMUP_STEPS) for case in TIMED_SHAPES]
        for index, (case, steps, timed_from) in enumerate(cases):
            record = run_case(case, index, steps, timed_from, master, recomputation, block, budget)
            result["cases"].append(record)
            result["reasons"] += [f"{shape_text(case)}: {problem}" for problem in record["problems"]]
    except BlockFailure as failure:
        result["reasons"].append(str(failure))
    finally:
        recomputation.stop()
        block.stop()
        for log in (recomputation_log, block_log):
            if log is not None:
                log.close()
        if account is not None:
            stopped = stop_account(account)
            result["processes_left_behind"] = stopped["found"]
            result["kills_by_root"] = stopped["kills_by_root"]
            shutil.rmtree(home, ignore_errors=True)

    # The rate over the workload is kept whenever all four shapes were timed, and it is the score
    # only when nothing was wrong.
    result["block_seconds"] = round(BLOCK_LIMIT_SECONDS - budget["left"], 1)
    medians = [record["median_seconds"] for record in result["cases"] if "median_seconds" in record]
    if len(medians) == len(TIMED_SHAPES):
        rate = examples_per_second(medians)
        result["examples_per_second"] = rate
        if not result["reasons"]:
            result["valid"] = True
            result["score"] = rate
    return result


def case_lines(record: dict) -> list[str]:
    """A case's lines of the report."""
    case = record["case"]
    verdict = "FAILED" if record["problems"] else "ok    "
    head = f"  {verdict} {shape_text(case)}"
    if "median_seconds" in record:
        head += f": {record['median_seconds'] * 1000:.2f} ms a step"
    lines = [head]

    if record["errors"]:
        errors = ", ".join(f"{RESULTS[name]} {error:.1e}" for name, error in record["errors"].items())
        lines.append(f"         largest errors: {errors} (limit {LIMITS[case['dtype']]:g})")
    # Only whether a kernel was launched is said. The number comes from the block's process, which
    # could put anything it knows into it.
    launches = record["triton_launches"]
    if launches and all(launches[phase] for phase in PHASES):
        lines.append("         a Triton kernel was launched in the forward and in the backward of every checked step")
    lines += [f"         {problem}" for problem in record["problems"]]
    return lines


def report_text(result: dict) -> str:
    """The report a grade shows: the verdict and the score, then every case. The errors are over
    every checked step. The seed it ends with repeats the run's cases and inputs."""
    reasons = result["reasons"]
    if result["valid"]:
        lines = ["valid", f"score: {result['score']:.1f} examples per second"]
    else:
        lines = [f"invalid: {reasons[0] if reasons else 'the measurement did not finish'}"]
        if len(reasons) > 1:
            lines.append(f"({len(reasons) - 1} more below)")
        if "examples_per_second" in result:
            rate = result["examples_per_second"]
            lines.append(f"no score (the timed steps ran at {rate:.1f} examples per second)")

    timed = [record for record in result["cases"] if record["timed"]]
    checks = [record for record in result["cases"] if not record["timed"]]
    if timed:
        lines += ["", f"timed shapes (the median of the {TIMED_STEPS} timed steps, every step checked):"]
    for record in timed:
        lines += case_lines(record)
    if checks:
        lines += ["", "check cases:"]
    for record in checks:
        lines += case_lines(record)

    expected = len(TIMED_SHAPES) + len(check_cases(result["seed"]))
    if result["cases"] and len(result["cases"]) < expected:
        lines += ["", f"cases not run or not finished: {expected - len(result['cases'])}"]
    lines += ["", f"seed: {result['seed']}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=Path, default=DEFAULT_BLOCK)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--result", type=Path, default=None)
    parser.add_argument("--logs", type=Path, default=None)
    parser.add_argument("--user", default=None)
    arguments = parser.parse_args()

    if not arguments.block.is_file():
        print(f"there is no file {arguments.block}", file=sys.stderr)
        return 2
    master = arguments.seed if arguments.seed is not None else secrets.token_hex(16)
    try:
        result = measure(arguments.block.resolve(), master, arguments.user, arguments.logs)
    except MeasureFault as fault:
        print(f"measure.py could not measure: {fault}", file=sys.stderr)
        return 2

    result["report"] = report_text(result)
    if arguments.result is not None:
        arguments.result.write_text(json.dumps(result, indent=2) + "\n")
    print(result["report"], end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
