"""The evaluation of one set of items for a grade: evaluate.py run on the checkpoint over the set's items under
one engine load, retried with the GPU freed when the engine does not come up, and the set's result read back.
tests/grade.py runs one of these for the public set and one for the private set at the same time, each on a GPU
of its own (CUDA_VISIBLE_DEVICES) and half of the grading machine's CPUs.

The evaluation runs every item of the set under each of three fixed seeds. How the engine runs (its memory share, CUDA graphs
or eager mode, its sequence cap) is data, never what it decodes:
- model.json: the family's decode settings and max_checkpoint_gib, the cap on the checkpoint's size
- engine.json (inference/engine_settings.py): the family's engine settings, which spec.json's "engine" departs from
The settings used, and where each came from, are in the report (each set's engine record).

A set's attempts share one time limit, spec.json's evaluate_timeout_sec. An attempt is tried again only when it
failed within LOAD_ATTEMPT_SEC of its start (the engine did not come up): one that ran out of time, or failed later,
would only do the same again.
"""

from __future__ import annotations

import functools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# The engine settings that are the grading's (inference/engine_settings.py GRADING): the seeds go to evaluate.py
# as --seeds, never to the engine.
GRADING_SETTINGS = ("seeds", "subset")
DECODE_ATTEMPTS = 3
LOAD_ATTEMPT_SEC = 1200
GPU_FREE_THRESHOLD_MIB = 2048
GPU_FREE_WAIT_SEC = 180


def engine_settings(evaluator_dir: Path) -> Any:
    """The evaluator's inference/engine_settings.py, loaded from its file: the settings are resolved before any
    engine starts, whatever the import path holds."""
    import importlib.util

    path = Path(evaluator_dir) / "inference" / "engine_settings.py"
    spec = importlib.util.spec_from_file_location("harness_engine_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gpu_memory_used_mib(gpu: str | None) -> int | None:
    """Used memory on the set's GPU as nvidia-smi reports it (the busiest GPU's when gpu is None), None when the
    tool is absent. nvidia-smi lists every GPU of the machine whatever CUDA_VISIBLE_DEVICES says, so the set's own
    is named: the other set's engine holds the other GPU for as long as it runs."""
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if gpu is not None:
        command += ["-i", gpu]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    used = [int(value) for value in completed.stdout.split()]
    return max(used) if used else None


def free_gpu(gpu: str | None) -> str:
    """Wait until the set's GPU's memory is released: vLLM refuses to start while the memory it wants is taken, and
    a process's memory comes back some seconds after it dies. Nothing is killed here: an evaluation attempt ends its
    own processes (run_attempt)."""
    deadline = time.time() + GPU_FREE_WAIT_SEC
    while True:
        used = _gpu_memory_used_mib(gpu)
        if used is None or used < GPU_FREE_THRESHOLD_MIB:
            return "no gpu query" if used is None else f"{used} MiB in use"
        if time.time() > deadline:
            return f"{used} MiB still in use after {GPU_FREE_WAIT_SEC} s"
        time.sleep(5)


def _started_by(root: int) -> list[int]:
    """Every process under `root`, read from /proc (none where there is no /proc)."""
    parents: dict[int, int] = {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            parents[int(entry.name)] = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    found, under = [], [root]
    while under:
        parent = under.pop()
        children = [process_id for process_id, parent_id in parents.items() if parent_id == parent]
        found += children
        under += children
    return found


def run_attempt(
    command: list[str],
    log_path: Path,
    timeout: float,
    env: dict[str, str] | None = None,
    cpus: list[int] | None = None,
) -> int | None:
    """One evaluation attempt: its exit code, or None when it gave no result in time. It runs in a process group of
    its own on `cpus` (every CPU when None), and however it ends, everything it started is ended with it: the engine
    is a child of evaluate.py and keeps the GPU after its parent is gone, so an attempt that ran out of time would
    leave the next one no memory."""

    def confine() -> None:
        if cpus:
            os.sched_setaffinity(0, cpus)

    with open(log_path, "w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
            preexec_fn=confine,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            # Read first: a child of a dead process is no longer under it.
            started = _started_by(process.pid)
            for kill, target in [(os.killpg, process.pid)] + [(os.kill, process_id) for process_id in started]:
                try:
                    kill(target, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            process.wait()


def first_error(log_path: Path) -> str:
    """The first line of the evaluator's output that names an exception, so a failure says what failed without the
    whole log. vLLM prints the root cause in a subprocess well before the final wrapper exception. Only the lines
    before the first result line are read: evaluate.py prints a set's metrics when the set is done."""
    lines = log_path.read_text(errors="replace").splitlines()
    results_from = next((index for index, line in enumerate(lines) if line.startswith('{"set"')), len(lines))
    lines = lines[:results_from]
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("Traceback", "  File", "^", "During handling")):
            continue
        if "Error" in stripped or "error:" in stripped.lower():
            return stripped[:400]
    return (lines[-1] if lines else "no output")[:400]


class Grader:
    """The evaluation of sets of items with the evaluator in `evaluator_dir` (evaluate.py, engine.json, spec.json,
    chat_template.jinja)."""

    def __init__(self, evaluator_dir: Path) -> None:
        self.dir = Path(evaluator_dir)
        self.spec = json.loads((self.dir / "spec.json").read_text())

    @functools.cached_property
    def resolved(self) -> dict[str, Any]:
        """The settings the grading runs with, and where each came from: the family's engine.json for the GPU found,
        then spec.json."""
        return engine_settings(self.dir).resolve(self.dir / "engine.json", spec=self.spec, side="judge")

    @functools.cached_property
    def seeds(self) -> int:
        return int(self.resolved["settings"]["seeds"])

    @functools.cached_property
    def time_limit(self) -> int:
        """Every attempt of one set together, in seconds."""
        return int(self.spec["evaluate_timeout_sec"]) * self.seeds

    def engine(self) -> dict[str, Any]:
        """The settings this set's evaluation runs with, and the engines that starts on the GPUs it sees."""
        settings = engine_settings(self.dir)
        record = dict(self.resolved)
        if record["settings"].get("subset") is not None:
            raise RuntimeError("the engine settings ask for a subset of the items, and a grade decodes every item")
        listed, source = settings.accelerator_listing(record["backend"])
        record["engines"] = settings.engine_count(record["settings"], len(listed), source)
        record["visible_gpus"] = len(listed)
        record["gpu_source"] = source
        return record

    def evaluate_set(
        self,
        submission: Path,
        work: Path,
        name: str,
        items: Path,
        answers: Path,
        env: dict[str, str],
        cpus: list[int] | None,
    ) -> dict[str, Any]:
        """One set's evaluation: evaluate.py over its items under one engine load, with `env` as the attempts'
        environment (the set's GPU, its id range and work folders) and on `cpus`. The result comes back with its
        items, as evaluate.py writes it to work/<name>.json, and with the engine record."""
        work.mkdir(parents=True, exist_ok=True)
        record = self.engine()
        engine = {key: value for key, value in record["settings"].items() if key not in GRADING_SETTINGS}
        command = [
            sys.executable,
            str(self.dir / "evaluate.py"),
            "--model-path",
            str(submission),
            "--out-dir",
            str(work),
            "--template-path",
            str(self.dir / "chat_template.jinja"),
            "--engine",
            json.dumps(engine, sort_keys=True),
            "--seeds",
            str(self.seeds),
            "--set",
            f"{name}={items},{answers}",
        ]
        gpu = env.get("CUDA_VISIBLE_DEVICES")
        print(
            f"{name}: engine {record['settings']} ({record['engines']} engine(s) on {record['visible_gpus']} visible "
            f"GPU(s), {record['gpu'] or 'no GPU named'}), CPUs {cpus or 'all'}",
            flush=True,
        )

        deadline = time.monotonic() + self.time_limit
        failures: list[str] = []
        finished = False
        for attempt in range(1, DECODE_ATTEMPTS + 1):
            gpu_state = free_gpu(gpu)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failures.append(f"attempt {attempt}: not started, the time limit was up")
                break
            print(
                f"{name}: evaluate attempt {attempt} of {DECODE_ATTEMPTS}, gpu {gpu}: {gpu_state}, "
                f"{remaining:.0f} s left",
                flush=True,
            )
            log_path = work / f"evaluate.attempt{attempt}.log"
            started = time.monotonic()
            exit_code = run_attempt(command, log_path, remaining, env, cpus)
            if exit_code == 0:
                finished = True
                break
            if exit_code is None:
                failures.append(f"attempt {attempt}: no result within the {self.time_limit} s allowed")
                break
            failures.append(f"attempt {attempt}: evaluate.py exited {exit_code}, {first_error(log_path)}")
            if time.monotonic() - started > LOAD_ATTEMPT_SEC:
                failures.append("not tried again: the attempt ran for longer than an engine takes to come up")
                break
        if not finished:
            raise RuntimeError(f"the {name} set's evaluation failed:\n" + "\n".join(failures))

        result_path = work / f"{name}.json"
        if not result_path.is_file():
            raise RuntimeError(f"evaluate.py wrote no result for the {name} set")
        result = json.loads(result_path.read_text())
        result["engine"] = record
        return result
