#!/usr/bin/env python3
"""Grade a submitted adapter: check /app/adapter against the requirements in metric.py,
then run evaluate.py on the hidden puzzles, which merges the adapter into the base model, decodes
every puzzle and scores the public and the private ones.

    python3 /tests/grade.py [--adapter /app/adapter] [--out /logs/verifier]

Writes reward.json (valid, and public and private when there is a score), report.txt (what the
agent is shown: the public accuracy, never a private number), report.json (everything but the
completions), evaluate.log (what evaluate.py printed) and completions.jsonl.gz (each puzzle's
completion, the answer read from it and whether it is right, for whoever reads the grade
afterwards: the agent never sees it).

Two things make a grade invalid, with valid = 0 and the reason: an adapter that does not meet the
requirements, and an evaluation that has no result after 45 minutes. Anything else that goes
wrong (no GPU, the engine failing to start) is the grading machine's fault, not the adapter's: it
raises before reward.json is written, so the grade is recorded as failed and the same submission
can be sent again.

evaluate.py runs as a separate program so that it can be stopped at the time limit, and so that
an engine that does not shut down cleanly cannot keep this one from writing the result: the
result is the file evaluate.py writes once the scores are in, and it counts whenever it is
there, however the program ended after that.

The private score is in that file and in report.json and reward.json, which the agent never
sees. It is in nothing that is printed: what a failed grade prints goes back to the agent as the
error, so evaluate.py prints the public part only, and this program quotes evaluate.py's output
only when there is no result at all.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

HIDDEN_PUZZLES = HERE / "data" / "test.csv"  # id, family, tier, prompt, answer, usage
EXPECTED_PUZZLES = {"Public": 192, "Private": 288}
TIME_LIMIT_SECONDS = 2700
COMPLETIONS_FILE = "completions.jsonl.gz"
LOG_TAIL_CHARACTERS = 1500


def check_hidden_puzzles() -> None:
    """The grading image must hold the whole hidden set, or a score would be on something else."""
    with open(HIDDEN_PUZZLES, newline="") as handle:
        counts = Counter(row["usage"] for row in csv.DictReader(handle))
    if dict(counts) != EXPECTED_PUZZLES:
        raise RuntimeError(f"{HIDDEN_PUZZLES} holds {dict(counts)}, not {EXPECTED_PUZZLES}")


def require_gpu() -> None:
    """The decode runs in vLLM on a CUDA GPU, so a grade without one would say nothing about the
    adapter. NVML answers without starting CUDA in this process."""
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("this machine cannot grade: no CUDA GPU is visible")


def evaluate(adapter: Path, log: Path) -> dict | None:
    """evaluate.py's result on the hidden puzzles, or None when the time limit came before it had
    one. The result file is read whenever it is there: after a clean exit, after an exit with an
    error and after the time limit alike, since evaluate.py writes it whole and only once every
    puzzle is scored."""
    result_file = Path(tempfile.mkdtemp(prefix="grade-")) / "result.json"
    command = [
        sys.executable,
        str(HERE / "evaluate.py"),
        "--adapter",
        str(adapter),
        "--puzzles",
        str(HIDDEN_PUZZLES),
        "--out",
        str(result_file),
    ]
    exit_code = None
    with open(log, "wb") as handle:
        try:
            finished = subprocess.run(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=TIME_LIMIT_SECONDS,
                check=False,
            )
            exit_code = finished.returncode
        except subprocess.TimeoutExpired:
            pass

    if result_file.is_file():
        return json.loads(result_file.read_text())
    if exit_code is None:
        return None
    tail = log.read_text(errors="replace")[-LOG_TAIL_CHARACTERS:]
    raise RuntimeError(f"evaluate.py exited {exit_code} without a result: {tail}")


def write_completions(items: list[dict], out_dir: Path) -> None:
    """Each puzzle's completion with what it was scored as, one gzipped JSON line each in
    out_dir/COMPLETIONS_FILE. report.json keeps only their hash."""
    with gzip.open(out_dir / COMPLETIONS_FILE, "wt", encoding="utf-8") as completions:
        for item in items:
            completions.write(json.dumps(item) + "\n")


def grade(adapter: Path, out_dir: Path) -> dict:
    """The whole grade, as report.json keeps it. evaluate.py's output and the completions go to
    out_dir (write_completions)."""
    check_hidden_puzzles()
    report = {"adapter": str(adapter), "valid": False, "reason": None}

    errors = metric.validate_adapter_dir(adapter)
    if errors:
        return {**report, "reason": "the adapter does not meet the requirements", "errors": errors}

    require_gpu()
    started = time.time()
    result = evaluate(adapter, out_dir / "evaluate.log")
    report["evaluate_seconds"] = round(time.time() - started, 1)
    if result is None:
        minutes = TIME_LIMIT_SECONDS // 60
        reason = f"the grade ran for more than {minutes} minutes and was stopped"
        return {**report, "reason": reason}
    if result["status"] != "valid":
        raise RuntimeError(f"evaluate.py refused an adapter that passed the checks: {result}")
    try:
        write_completions(result["items"], out_dir)
    except Exception as error:  # noqa: BLE001  keeping the completions never costs the grade
        print(f"the completions were not kept: {type(error).__name__}: {error}", flush=True)

    return {
        **report,
        "valid": True,
        "scores": {"public": result["public"], "private": result["private"]},
        "family_accuracy": {
            "public": result["public_detail"],
            "private": result["private_detail"],
        },
        "completions": result["gen_stats"],
        "public_completions": result["public_gen_stats"],
        "completions_sha256": result["completions_sha256"],
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with no private number in it. The token counts are over
    the public puzzles only: over all 480 they would count the private puzzles whose completions
    ran long, and an adapter can choose which puzzles those are. report.json keeps both."""
    if not report["valid"]:
        errors = [f"  {error}" for error in report.get("errors", [])]
        lines = [f"invalid: {report['reason']}", *errors]
        return "\n".join(lines) + "\n"

    completions = report["public_completions"]
    lines = [
        "valid",
        f"public score: {report['scores']['public']:.5f} "
        f"(accuracy on the {EXPECTED_PUZZLES['Public']} public puzzles)",
        "",
        "accuracy on each family's public puzzles:",
        *(
            f"  {family}  {accuracy:.5f}"
            for family, accuracy in report["family_accuracy"]["public"].items()
        ),
        "",
        f"completions, over the {EXPECTED_PUZZLES['Public']} public puzzles:",
        f"  median length: {completions['p50_tokens']:,} tokens",
        f"  longest: {completions['max_tokens']:,} tokens",
        f"  cut off at the token limit: {completions['n_truncated']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=Path("/app/adapter"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    report = grade(arguments.adapter, arguments.out)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(report["scores"])
    text = shown(report)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(text)
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
