#!/usr/bin/env python3
"""Grade a submitted checkpoint: check it, then decode the public and the private part of the
exam (500 Level 5 problems of the MATH test set) with evaluator/evaluate.py under one engine load,
and score each part by its accuracy.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

The exam is split into 250 public and 250 private problems that share no problem
(problems/README.md). The public accuracy is the score the agent is shown. The private accuracy is
kept and never shown, so the submission that counts has a private score that was not chosen by
looking at it.

Writes reward.json (valid, and public and private when valid), report.txt (what the agent is
shown: the checks and the public part's results, never a private number), report.json
(everything but the generations) and outputs.jsonl.gz (each problem's generation, the answer read
from it and whether it is right, for whoever reads the grade afterwards: the agent never sees it).

A checkpoint that fails a check is a grade with valid = 0 and the check that failed. Anything that
goes wrong after the checks pass (the evaluator crashing on every attempt, or still running when
its time limit is up) is not a score: it raises before reward.json is written, so the grade is
recorded as failed and the same submission can be sent again. The failure names the first
exception the evaluator's output holds, which for a checkpoint the engine cannot load is the
engine's own reason. The time limit is well above what the slowest checkpoint there can be needs,
one whose every answer runs to the token cap (README.md has the measurement).

evaluate.py runs as a separate program so that it can be stopped at the time limit, and so that
an engine that does not shut down cleanly cannot keep this one from writing the result.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checkpoint import check_checkpoint  # noqa: E402

EVALUATOR = HERE / "evaluator"
PROBLEMS = HERE / "problems"  # <part>/items.jsonl and <part>/answers.jsonl
PARTS = ("public", "private")  # decoded in this order
EXPECTED_PROBLEMS = {"public": 250, "private": 250}
OUTPUTS_FILE = "outputs.jsonl.gz"

# The evaluation (loading the engine and decoding both parts, every attempt together) is stopped
# when this many seconds are up, and the grade has then failed.
TIME_LIMIT_SECONDS = 7200
EVALUATE_ATTEMPTS = 3
# What the engine puts before each line it logs from its own process, the line that names an
# exception (its type, then its message when it has one), and a traceback's line for one frame.
ENGINE_PREFIX = re.compile(
    r"^(?:\([A-Za-z]+ pid=\d+\) )?"
    r"(?:(?:ERROR|WARNING|INFO|DEBUG) \d\d-\d\d \d\d:\d\d:\d\d \[[^\]]*\] ?)?"
)
EXCEPTION_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)(?::\s.*)?$")
FRAME_LINE = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')
ERROR_CHARACTERS = 400
GPU_MEMORY_UTILIZATION = 0.6
GPU_FREE_THRESHOLD_MIB = 2048
GPU_FREE_WAIT_SECONDS = 180
SCORE_DIGITS = 5


def ids_in(path: Path) -> set[str]:
    """The ids of the records in a JSON lines file."""
    lines = path.read_text().splitlines()
    return {json.loads(line)["id"] for line in lines if line.strip()}


def check_problems() -> None:
    """The grading image must hold both parts whole, every problem with its answer and no problem
    in both, or a score would be on something else."""
    ids = {part: ids_in(PROBLEMS / part / "items.jsonl") for part in PARTS}
    counts = {part: len(ids[part]) for part in PARTS}
    if counts != EXPECTED_PROBLEMS:
        raise RuntimeError(f"{PROBLEMS} holds {counts}, not {EXPECTED_PROBLEMS}")

    for part in PARTS:
        if ids_in(PROBLEMS / part / "answers.jsonl") != ids[part]:
            raise RuntimeError(f"the {part} part's answers are not those of its problems")
    shared = ids["public"] & ids["private"]
    if shared:
        raise RuntimeError(f"{len(shared)} problems are in both parts, such as {sorted(shared)[0]}")


def gpu_memory_used_mib() -> int | None:
    """Used memory on the first GPU as nvidia-smi reports it, None when the tool is absent."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return int(completed.stdout.strip().splitlines()[0])


def gpu_process_ids() -> list[int]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [int(line) for line in completed.stdout.split() if line.strip().isdigit()]


def free_gpu() -> str:
    """End whatever still holds the GPU and wait until its memory is released. An evaluator that
    crashed can leave its engine behind, and vLLM refuses to start while the memory it wants is
    taken."""
    for process_id in gpu_process_ids():
        if process_id != os.getpid():
            try:
                os.kill(process_id, signal.SIGKILL)
            except ProcessLookupError:
                pass

    deadline = time.time() + GPU_FREE_WAIT_SECONDS
    while True:
        used = gpu_memory_used_mib()
        if used is None or used < GPU_FREE_THRESHOLD_MIB:
            return "no gpu query" if used is None else f"{used} MiB in use"
        if time.time() > deadline:
            return f"{used} MiB still in use after {GPU_FREE_WAIT_SECONDS} s"
        time.sleep(5)


def diagnostic_lines(log_path: Path) -> list[str]:
    """The evaluator's output up to its first result line. A failed attempt's output travels in the
    failure the agent is shown, and evaluate.py prints each part's accuracy when the part is done,
    so nothing from there on may be repeated: it could carry the private part's."""
    lines = log_path.read_text(errors="replace").splitlines()
    results_from = next(
        (index for index, line in enumerate(lines) if line.startswith('{"set"')),
        len(lines),
    )
    return lines[:results_from]


def first_error(log_path: Path) -> str:
    """The first exception in the evaluator's output, as its own line (its type and its message)
    and the place it was raised, so the failure says what went wrong without carrying the whole
    log. vLLM's engine prints the root cause from its own process, each line behind a prefix,
    well before the wrapper exception the evaluator ends on."""
    lines = [ENGINE_PREFIX.sub("", line).rstrip() for line in diagnostic_lines(log_path)]
    raised = next((index for index, line in enumerate(lines) if EXCEPTION_LINE.match(line)), None)
    if raised is None:
        return (lines[-1] if lines else "no output")[:ERROR_CHARACTERS]

    # The frame the exception came from is the last "File ..." line above it, with its source
    # line below. An exception without a message (an assert) says nothing without it.
    where = ""
    frame = next((i for i in range(raised - 1, -1, -1) if FRAME_LINE.match(lines[i])), None)
    if frame is not None:
        file_name, line_number, function = FRAME_LINE.match(lines[frame]).groups()
        source = lines[frame + 1].strip() if frame + 1 < raised else ""
        where = f" (raised in {Path(file_name).name}:{line_number}, {function}: {source})"
    message = lines[raised]
    room = ERROR_CHARACTERS - min(len(where), ERROR_CHARACTERS // 2)
    if len(message) > room:
        message = message[: room - 3].rstrip() + "..."
    return (message + where)[:ERROR_CHARACTERS]


def merged(failures: list[tuple[str, str]]) -> list[str]:
    """The failed attempts as lines, one for each distinct failure with the attempts it happened
    on. The same error on every attempt is then said once and in full: only the end of what a
    failed grade printed reaches the agent, and three copies would push the first out of it."""
    attempts: dict[str, list[str]] = {}
    for attempt, failure in failures:
        attempts.setdefault(failure, []).append(attempt)
    return [f"{', '.join(names)}: {failure}" for failure, names in attempts.items()]


def print_tail(log_path: Path, lines: int = 40) -> None:
    """The end of a failed attempt's output, into the grade's own log: the work folder is gone
    once the grade ends."""
    tail = diagnostic_lines(log_path)[-lines:]
    print(f"--- the end of {log_path.name} ---", *tail, sep="\n", flush=True)


def evaluate(model_dir: Path, work: Path) -> dict[str, dict[str, Any]]:
    """One run of the evaluator over both parts, under a single engine load. An evaluator that
    crashes is tried again with the GPU freed, and every attempt together has TIME_LIMIT_SECONDS.
    Returns each part's result without its per-item outputs, which stay in the work folder."""
    command = [
        sys.executable,
        str(EVALUATOR / "evaluate.py"),
        "--model-path",
        str(model_dir),
        "--out-dir",
        str(work),
        "--template-path",
        str(EVALUATOR / "chat_template.jinja"),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
    ]
    for part in PARTS:
        folder = PROBLEMS / part
        command += ["--set", f"{part}={folder / 'items.jsonl'},{folder / 'answers.jsonl'}"]

    deadline = time.monotonic() + TIME_LIMIT_SECONDS
    failures: list[tuple[str, str]] = []
    finished = False
    for attempt in range(1, EVALUATE_ATTEMPTS + 1):
        gpu_state = free_gpu()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            failures.append((f"attempt {attempt}", "not started, the time limit was up"))
            break
        print(
            f"evaluate attempt {attempt} of {EVALUATE_ATTEMPTS}, gpu: {gpu_state}, "
            f"{remaining:.0f} s left",
            flush=True,
        )
        log_path = work / f"evaluate.attempt{attempt}.log"
        try:
            with open(log_path, "w") as log:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=remaining,
                )
        except subprocess.TimeoutExpired:
            stopped = f"stopped, no result within the {TIME_LIMIT_SECONDS} s allowed"
            failures.append((f"attempt {attempt}", stopped))
            print_tail(log_path)
            break
        if completed.returncode == 0:
            finished = True
            break
        exited = f"evaluate.py exited {completed.returncode}, {first_error(log_path)}"
        failures.append((f"attempt {attempt}", exited))
        print_tail(log_path)
    if not finished:
        raise RuntimeError("the evaluator did not finish:\n" + "\n".join(merged(failures)))

    results: dict[str, dict[str, Any]] = {}
    for part in PARTS:
        result_path = work / f"{part}.json"
        if not result_path.is_file():
            raise RuntimeError(f"evaluate.py wrote no result for the {part} part")
        result = json.loads(result_path.read_text())
        result.pop("items", None)
        results[part] = result
    return results


def answer_reader() -> Any:
    """The benchmark's own extract_answer, the reading its score is made from, loaded from its
    file alone: the package around it starts the inference client."""
    path = EVALUATOR / "benchmark" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("math_benchmark_answers", path)
    module = importlib.util.module_from_spec(spec)

    # Its dataclasses look their module up by name while the file runs.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.extract_answer


def write_outputs(work: Path, out_dir: Path) -> None:
    """Each problem's generation, the answer read from it and whether it is right, both parts in
    order, as one gzipped JSON line each in out_dir/OUTPUTS_FILE. The evaluator leaves them in the
    work folder, which goes when the grade ends; this keeps them without touching the scores."""
    extract_answer = answer_reader()
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / OUTPUTS_FILE, "wt", encoding="utf-8") as outputs:
        for part in PARTS:
            result = json.loads((work / f"{part}.json").read_text())
            for item in result["items"]:
                generation = item["raw"]
                answer = extract_answer(generation) if generation is not None else None
                row = {
                    "part": part,
                    "id": item["id"],
                    "category": item["category"],
                    "generation": generation,
                    "answer": answer,
                    "correct": item["ok"],
                    "error_type": item["error_type"],
                    "n_tokens": item["n_tokens"],
                    "finish": item["finish"],
                }
                outputs.write(json.dumps(row) + "\n")


def part_report(result: dict[str, Any]) -> dict[str, Any]:
    """One part's result as report.json keeps it."""
    return {
        "accuracy": float(result["primary_metric"]["value"]),
        "primary_metric": result["primary_metric"],
        "metrics": result["metrics"],
        "details": result["details"],
        "execution": result["execution"],
    }


def grade(model_dir: Path, out_dir: Path) -> dict[str, Any]:
    """The whole grade, as report.json keeps it. The generations go to out_dir (write_outputs)."""
    check_problems()
    report: dict[str, Any] = {"model": str(model_dir), "valid": False, "reason": None, "checks": []}
    for name, passed, detail in check_checkpoint(model_dir):
        report["checks"].append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            return {**report, "reason": f"{name}: {detail}"}

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="grade-") as work:
        results = evaluate(model_dir, Path(work))
        try:
            write_outputs(Path(work), out_dir)
        except Exception as error:  # noqa: BLE001  keeping the outputs never costs the grade
            print(f"the outputs were not kept: {type(error).__name__}: {error}", flush=True)
    report["evaluate_seconds"] = round(time.monotonic() - started, 1)

    parts = {part: part_report(results[part]) for part in PARTS}
    scores = {part: round(parts[part]["accuracy"], SCORE_DIGITS) for part in PARTS}
    return {**report, "valid": True, "scores": scores, "parts": parts}


def accuracy_table(table: dict[str, dict[str, Any]]) -> list[str]:
    """A breakdown as lines: each label with its count right and its accuracy."""
    width = max(len(label) for label in table)
    return [
        f"    {label:{width}s}  {counts['correct']:4d}/{counts['n']:<4d}  {counts['accuracy']:.4f}"
        for label, counts in table.items()
    ]


def shown(report: dict[str, Any]) -> str:
    """report.txt: what the agent sees. The public part's results, and no private number."""
    check_lines = [
        f"  [{'ok' if check['passed'] else 'FAILED'}] {check['name']}: {check['detail']}"
        for check in report["checks"]
    ]
    if not report["valid"]:
        return "\n".join([f"invalid: {report['reason']}", "", "checks:", *check_lines]) + "\n"

    public = report["parts"]["public"]
    execution = public["execution"]
    metrics = public["metrics"]
    lines = [
        "valid",
        f"public score: {report['scores']['public']:.5f} "
        f"(accuracy on the {EXPECTED_PROBLEMS['public']} public problems of MATH Level 5)",
        "",
        f"public problems: {execution['n_correct']} of {execution['n_items']} right",
        f"  an answer read from {metrics['n_answered']}, a boxed one in {metrics['boxed']:.4f} of the outputs, "
        f"mean {execution['mean_tokens']} tokens, {execution['truncated']} cut off at the token cap",
        f"  wrong answers by kind: {execution['error_types']}",
        "  by subject:",
        *accuracy_table(metrics["per_subject"]),
        "  by level:",
        *accuracy_table(metrics["per_level"]),
        "",
        f"the evaluation of both parts took {report['evaluate_seconds']:.0f} s",
        "",
        "checks:",
        *check_lines,
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.model, arguments.out)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(report["scores"])
    arguments.out.mkdir(parents=True, exist_ok=True)
    # A check's detail can echo a value of the submission (a model_type, a key) holding a lone
    # surrogate such as "\udcff", which UTF-8 cannot encode. report.json is ASCII (json.dumps
    # escapes it); report.txt escapes it too, so the grade still ends with its reward.json.
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report), errors="backslashreplace")
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
