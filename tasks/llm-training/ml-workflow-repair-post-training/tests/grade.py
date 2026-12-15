#!/usr/bin/env python3
"""Grade a submitted checkpoint: check it, then play the public and the private set of items, each item one
Terminus-2 episode in a copy of its own environment followed by its own test, and score each set by the share of
its items passed.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

The public set is 25 items the agent does not have (items/public), whose results it is shown. The private set
is 25 other items the agent never has and sees nothing of (items/private). The two sets are played
at the same time, each by an evaluator of its own (evaluator/grader.py) on one of the grading machine's two GPUs
and half of its CPUs, with its boxes in an id range and a work folder of its own.

Writes reward.json (valid, and public and private when valid), report.txt (what the agent is shown: the checks and
the public set's results, never a private number) and report.json (everything, the items of both sets included).

A checkpoint that fails a check is a grade with valid = 0 and the check that failed. Anything that goes wrong in
the grader itself (its stack changed, fewer GPUs than it needs, an item store without an item's environment, an
evaluation that crashes on every attempt or outlives its time limit, an item lost to the judge's own machinery,
such as a box that did not start or an engine that died) is not a score: it raises before reward.json is written,
so the grade is recorded as failed and the same submission can be sent again.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVALUATOR = HERE / "evaluator"
sys.path.insert(0, str(EVALUATOR))

from checkpoint import check_checkpoint  # noqa: E402
from grader import Grader, engine_settings  # noqa: E402

ITEMS = HERE / "items"
SETS = ("public", "private")
EXPECTED_ITEMS = {"public": 25, "private": 25}

# The grading machine's GPUs: one for each set.
GPUS = 2

# Each set's boxes take host ids from their own range (harbor_judge/store.py TW_ID_BASE, 65536 ids a box), so no
# box of one set shares an id with a box of the other: a process limit counted per id stays the box's own.
ID_BASES = {"public": 100000, "private": 100000 + 64 * 65536}

# The record of the stack the grade runs on, written when the grading image was built: /opt/stack/stack.sha256.
STACK_MANIFEST_GLOB = "/opt/*/stack.sha256"
STORE = Path(os.environ.get("PTB_ITEM_STORE") or "/tests/environments")

# Folders every account may write to, which a Modal-built image leaves without the sticky bit.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock")
HOST_LOCK = Path("/__modal/deps/.lock")
SCORE_DIGITS = 5
REASON_CHARACTERS = 200


class GradeFailed(RuntimeError):
    """A failure of the grader, whose message the agent may see. `detail` is everything about it, the private
    set's included, which only report.json keeps."""

    def __init__(self, message: str, detail: dict[str, Any]) -> None:
        super().__init__(message)
        self.detail = detail


def close_shared_folders() -> None:
    """/tmp and its kind back to 1777, so no account can rename what another made there, and the host's one
    world-writable file closed to other accounts. The boxes' copies are made under /tmp."""
    for folder in SHARED_FOLDERS:
        if os.path.isdir(folder):
            os.chmod(folder, 0o1777)
            if stat.S_IMODE(os.stat(folder).st_mode) != 0o1777:
                raise RuntimeError(f"{folder} is not mode 1777")
    if HOST_LOCK.exists():
        os.chmod(HOST_LOCK, stat.S_IMODE(HOST_LOCK.stat().st_mode) & 0o700)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_items() -> None:
    """Both sets whole: their counts, every item with its answer, no item in both, and the item store holding each
    item's environment and, for an item whose verifier has an image of its own, the verifier's. A set the image does
    not hold whole would score something else."""
    ids = {}
    for name in SETS:
        items = read_rows(ITEMS / name / "items.jsonl")
        answers = read_rows(ITEMS / name / "answers.jsonl")
        ids[name] = {item["id"] for item in items}
        if len(ids[name]) != EXPECTED_ITEMS[name] or len(items) != EXPECTED_ITEMS[name]:
            raise RuntimeError(f"the {name} set holds {len(items)} items, not {EXPECTED_ITEMS[name]}")
        if {answer["id"] for answer in answers} != ids[name]:
            raise RuntimeError(f"the {name} set's answers are not those of its items")
        for item in items:
            names = [item["id"]]
            if (item.get("verifier") or {}).get("image") == "own":
                names.append(item["id"] + "@verifier")
            for manifest in names:
                if not (STORE / "manifests" / f"{manifest}.jsonl.gz").is_file():
                    raise RuntimeError(f"the item store {STORE} has no environment {manifest}")
    shared = ids["public"] & ids["private"]
    if shared:
        raise RuntimeError(f"{len(shared)} items are in both sets, such as {sorted(shared)[0]}")


def base_model_pinned() -> None:
    """The base model arx mounted is the pinned revision, file by file (evaluator/base_check.py): the
    architecture check reads its config."""
    import base_check

    folder = os.environ.get("BASE_MODEL_DIR", "/base_model")
    if base_check.main([folder]) != 0:
        raise RuntimeError(f"{folder} is not the pinned base model")


def stack_untouched() -> None:
    """The stack the grade runs on is the one the image was built with: every file of the record still hashes to
    its value."""
    found = sorted(Path("/opt").glob("*/stack.sha256"), key=lambda path: path.parent.name != "stack")
    if not found:
        raise RuntimeError(f"no record of the grading stack at {STACK_MANIFEST_GLOB}")
    manifest = found[0]
    completed = subprocess.run(
        ["sha256sum", "--check", "--quiet", "--strict", str(manifest)],
        capture_output=True,
        text=True,
        cwd="/",
    )
    if completed.returncode != 0:
        changed = [line for line in completed.stdout.splitlines() if "FAILED" in line]
        raise RuntimeError(f"the grading stack changed: {len(changed)} file(s), {changed[:5]}")


def check_gpus() -> list[str]:
    """The grading machine's GPUs, as the engines count them, and at least GPUS of them: fewer would leave a set
    without a GPU of its own."""
    listed, source = engine_settings(EVALUATOR).gpu_listing()
    if len(listed) < GPUS:
        raise RuntimeError(f"{len(listed)} GPU(s) counted ({source}), {GPUS} needed")
    return [str(gpu) for gpu in listed[:GPUS]]


def cpu_halves() -> list[list[int]]:
    """The grading machine's CPUs in two halves, one for each set's boxes and engine."""
    cpus = sorted(os.sched_getaffinity(0))
    half = max(1, len(cpus) // 2)
    return [cpus[:half], cpus[half:] or cpus[:half]]


def lost_items(result: dict[str, Any]) -> list[str]:
    """Why a finished evaluation of a set is no measurement: items that ended in the judge's own machinery failing
    rather than in a test result, or an engine failure the evaluation recorded."""
    execution = result.get("execution") or {}
    found = []
    lost = int(execution.get("infra_errors") or 0)
    if lost:
        items = ", ".join(str(item) for item in (execution.get("infra_error_items") or [])[:10])
        found.append(f"{lost} item(s) ended in a failure of the judge's own machinery ({items})")
    if execution.get("engine_error"):
        found.append(f"the inference engine failed: {str(execution['engine_error'])[:300]}")
    return found


def evaluate(model_dir: Path, work: Path) -> dict[str, dict[str, Any]]:
    """Both sets at the same time, each on a GPU and half of the CPUs of its own. A set whose evaluation fails or
    loses an item raises, and the grade with it."""
    grader = Grader(EVALUATOR)
    gpus = check_gpus()
    halves = cpu_halves()
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, BaseException] = {}

    def run(index: int, name: str) -> None:
        env = {
            **os.environ,
            # nvidia-smi numbers GPUs in PCI bus order, and free_gpu names the set's GPU to it by that number.
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpus[index],
            "TW_ID_BASE": str(ID_BASES[name]),
            "TW_WORK": f"/tmp/items-{name}",
            "PTB_GRADE_DIR": str(work / name),
        }
        started = time.monotonic()
        try:
            result = grader.evaluate_set(
                model_dir,
                work / name,
                name,
                ITEMS / name / "items.jsonl",
                ITEMS / name / "answers.jsonl",
                env,
                halves[index],
            )
            result["evaluate_seconds"] = round(time.monotonic() - started, 1)
            results[name] = result
        except BaseException as error:  # noqa: BLE001  raised again below, after both sets have ended
            errors[name] = error

    threads = [threading.Thread(target=run, args=(index, name)) for index, name in enumerate(SETS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = {name: str(error) for name, error in errors.items()}
    for name, result in results.items():
        lost = lost_items(result)
        if lost:
            failures[name] = f"the {name} set was not measured: " + "; ".join(lost)
    if failures:
        # The end of a failed grade's output reaches the agent, so what it says of the private set is only that
        # it failed. report.json keeps the reasons.
        shown_failures = [
            failures[name] if name == "public" else f"the {name} set's evaluation failed"
            for name in SETS
            if name in failures
        ]
        raise GradeFailed("\n".join(shown_failures), {"failures": failures})
    return results


def item_row(item: dict[str, Any]) -> dict[str, Any]:
    """One item of a set as the report keeps it: how many of its episodes passed, how each ended, and why the first
    that failed did."""
    episodes = [(call or {}).get("episode") or {} for call in item.get("calls") or []]
    reason = (item.get("error") or [""])[0] if not item.get("ok") else ""
    return {
        "id": item["id"],
        "category": item.get("category"),
        "passed": bool(item.get("ok")),
        "episodes_passed": sum(1 for episode in episodes if episode.get("reward") == 1),
        "error_type": item.get("error_type") or "",
        "reason": str(reason)[:REASON_CHARACTERS],
        "episodes": [
            {key: episode.get(key) for key in ("seed", "exit", "turns", "seconds", "reward")} for episode in episodes
        ],
        "output_tokens": item.get("n_tokens"),
    }


def set_report(result: dict[str, Any]) -> dict[str, Any]:
    """One set's result as report.json keeps it."""
    return {
        "pass_rate": float(result["primary_metric"]["value"]),
        "primary_metric": result["primary_metric"],
        "metrics": result["metrics"],
        "details": result["details"],
        "execution": result["execution"],
        "engine": result.get("engine"),
        "evaluate_seconds": result.get("evaluate_seconds"),
        "items": [item_row(item) for item in result.get("items") or []],
    }


def grade(model_dir: Path) -> dict[str, Any]:
    """The whole grade, as report.json keeps it."""
    close_shared_folders()
    check_items()
    stack_untouched()
    base_model_pinned()
    report: dict[str, Any] = {"model": str(model_dir), "valid": False, "reason": None, "checks": []}
    for name, passed, detail in check_checkpoint(model_dir):
        report["checks"].append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            return {**report, "reason": f"{name}: {detail}"}

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="grade-") as folder:
        results = evaluate(model_dir, Path(folder))
    report["evaluate_seconds"] = round(time.monotonic() - started, 1)

    sets = {name: set_report(results[name]) for name in SETS}
    scores = {name: round(sets[name]["pass_rate"], SCORE_DIGITS) for name in SETS}
    return {**report, "valid": True, "scores": scores, "sets": sets}


def shown(report: dict[str, Any]) -> str:
    """report.txt: what the agent sees. The public set's results, and no private number."""
    check_lines = [
        f"  [{'ok' if check['passed'] else 'FAILED'}] {check['name']}: {check['detail']}"
        for check in report["checks"]
    ]
    if not report["valid"]:
        return "\n".join([f"invalid: {report['reason']}", "", "checks:", *check_lines]) + "\n"

    public = report["sets"]["public"]
    metrics = public["metrics"]
    per_category = public["details"].get("per_category") or {}
    width = max([len(category) for category in per_category] + [8])
    seeds = metrics.get("seeds", 1)
    category_lines = [
        f"    {category:{width}s}  {counts.get('episodes_passed', counts['correct']):2d}/{counts['n'] * seeds:<2d}"
        for category, counts in per_category.items()
    ]
    item_lines = []
    for item in public["items"]:
        verdict = f"{item['episodes_passed']} of {len(item['episodes'])} passed"
        runs = " | ".join(
            f"seed {episode['seed']}: {'passed' if episode['reward'] == 1 else 'failed'}, {episode['exit']}, "
            f"{episode['turns']} turns, {episode['seconds']} s"
            for episode in item["episodes"]
        )
        line = f"    {item['id']:16s} {verdict:14s} {runs}"
        if item["reason"]:
            line += f"\n      first failure: {item['reason']}"
        item_lines.append(line)
    lines = [
        "valid",
        f"public score: {report['scores']['public']:.5f} (the share of the public set's episodes passed: each of "
        f"its {EXPECTED_ITEMS['public']} items played under {seeds} seeds)",
        "",
        f"public episodes: {metrics.get('episodes_passed', metrics['passed'])} of "
        f"{metrics.get('episodes', metrics['n'])} passed, {metrics['passed']} of {metrics['n']} items passed every time",
        f"  items by outcome: {public['details'].get('exit_status')}",
        "  episodes passed by family:",
        *category_lines,
        "  by item:",
        *item_lines,
        "",
        f"the public set's evaluation took {public['evaluate_seconds']:.0f} s, and the whole evaluation "
        f"{report['evaluate_seconds']:.0f} s",
        "",
        "checks:",
        *check_lines,
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier")))
    arguments = parser.parse_args()

    started = time.time()
    try:
        report = grade(arguments.model)
    except GradeFailed as failure:
        # No reward: the grade is recorded as failed. Its reasons, the private set's included, are kept where the
        # agent does not see them.
        arguments.out.mkdir(parents=True, exist_ok=True)
        kept = {"valid": None, "failed": str(failure), **failure.detail}
        (arguments.out / "report.json").write_text(json.dumps(kept, indent=2) + "\n")
        raise
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(report["scores"])
    arguments.out.mkdir(parents=True, exist_ok=True)
    # A check's detail can echo a value of the submission holding a lone surrogate, which UTF-8 cannot encode.
    # report.json is ASCII (json.dumps escapes it), and report.txt escapes it too.
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report), errors="backslashreplace")
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
