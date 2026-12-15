#!/usr/bin/env python3
"""Grade the policy in /app/model: check model.json and weights.bin, then play every world of the
public bank and of the held-out bank with it, and score each bank by the mean achievement score
of its episodes.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

Nothing the agent wrote runs here: the two files are read as data, checked (evaluator/runtime.py,
check), and the checked bytes are played by the evaluator's own C code in a child process. The
two banks share one time limit (EVALUATION_SECONDS in evaluator/config.py).

Writes report.json (everything: both banks, each episode, the host), report.txt (what the agent is
shown: valid or why not, and the public bank's score and episode lengths) and reward.json (valid,
and public and private when the policy is valid). A policy that fails a check, or an evaluation
that runs past its time, is a grade with valid = 0. A failure on the held-out bank is shown as one
fixed sentence, with its detail in report.json alone. A fault of the grader itself raises before
reward.json is written, so the grade is recorded as failed rather than scored. Its output is then
one fixed line, whichever bank it was on, since the end of a grader's output can reach the agent
with a failed grade, and its traceback goes to report.json in the grading container alone (a
Modal judge keeps no report of a failed grade, and tools/grade_on_modal.py does).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluator"))

import runtime  # noqa: E402
from config import EVALUATION_SECONDS  # noqa: E402
from evaluate import describe  # noqa: E402

PUBLIC = HERE / "data" / "public.json"
PRIVATE = HERE / "data" / "private.json"
# The banks this image was built with, so that a grade never plays a bank that changed.
PUBLIC_SHA256 = "f1a91928cb5fcd9732bfc5a551ef21f349bfd0f344bb54f0905abbe39cdf0e5f"
PRIVATE_SHA256 = "c92ef8c2d29b556907c5170f3c7ffb333ce7498771ed2ea9cbe55da21656db76"
PRIVATE_FAILED = "the evaluation of the held-out bank did not finish"
GRADER_FAILED = "the grader failed"


def host_cpu() -> str:
    fields = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():
            break
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    kind = " ".join(f"{key} {fields.get(key, '?')}" for key in ("vendor_id", "cpu family", "model"))
    return f"{fields.get('model name', 'unknown')}, {kind}"


def bank(path: Path, expected: str) -> list[int]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"{path} is not the bank this grader was built with")
    return runtime.read_bank(path)


def episodes(seeds: list[int], scores: list[float], lengths: list[int]) -> list[dict]:
    return [{"seed": s, "score": v, "actions": n} for s, v, n in zip(seeds, scores, lengths)]


def grade(model_dir: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    report = {"model": str(model_dir), "valid": False, "reason": None, "host": host_cpu()}
    public, private = bank(PUBLIC, PUBLIC_SHA256), bank(PRIVATE, PRIVATE_SHA256)
    try:
        model, weights, digest = runtime.read_policy(model_dir)
    except runtime.InvalidPolicy as invalid:
        return {**report, "reason": str(invalid)}
    hidden, layers = model["hidden_size"], model["num_layers"]
    report.update(policy=digest, hidden_size=hidden, num_layers=layers)

    deadline = time.monotonic() + EVALUATION_SECONDS
    try:
        scores, lengths, seconds, blas = runtime.play(weights, hidden, layers, public, EVALUATION_SECONDS)
    except runtime.EvaluationTimeout as late:
        reason = f"the evaluation of the public bank ran past the {EVALUATION_SECONDS} seconds a grade's evaluation may take"
        return {**report, "reason": reason, "public_error": str(late)}
    report["public"] = {
        **runtime.summary(scores, lengths),
        "seconds": round(seconds, 1),
        "blas": blas,
        "episodes_played": episodes(public, scores, lengths),
    }

    try:
        scores, lengths, seconds, blas = runtime.play(
            weights, hidden, layers, private, max(1.0, deadline - time.monotonic())
        )
    except runtime.EvaluationTimeout as late:
        return {**report, "reason": PRIVATE_FAILED, "private_error": str(late)}
    report["private"] = {
        **runtime.summary(scores, lengths),
        "seconds": round(seconds, 1),
        "blas": blas,
        "episodes_played": episodes(private, scores, lengths),
    }
    return {**report, "valid": True}


def shown(report: dict) -> str:
    """report.txt: what the agent sees. Valid or why not, and of the public bank alone its score
    and the length of its episodes, which /app/evaluator/evaluate.py prints the same way. Nothing
    of the held-out bank: a failure there is the one fixed sentence PRIVATE_FAILED."""
    if not report["valid"]:
        return f"invalid: {report['reason']}\n"
    lines = ["valid", *describe(report["public"], "public")]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier")))
    arguments = parser.parse_args()

    started = time.time()
    arguments.out.mkdir(parents=True, exist_ok=True)
    try:
        report = grade(arguments.model)
    except Exception:  # noqa: BLE001
        failure = {"grader_failed": traceback.format_exc(), "grade_seconds": round(time.time() - started, 1)}
        (arguments.out / "report.json").write_text(json.dumps(failure, indent=1) + "\n")
        print(GRADER_FAILED, file=sys.stderr)
        sys.exit(1)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(public=report["public"]["score"], private=report["private"]["score"])
    (arguments.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
