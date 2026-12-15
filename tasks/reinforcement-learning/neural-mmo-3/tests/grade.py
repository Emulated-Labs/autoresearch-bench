#!/usr/bin/env python3
"""Grade the policy in /app/model: check model.json and weights.bin, then play the public bank and
the private bank of worlds with it in the native evaluator and score both.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

The check is evaluator/runtime.py's submission, the same one `evaluate.py --check` runs for the
agent. The two files are read without following links, checked, and copied into a folder of the
grader's own, and both evaluations play that copy. Each evaluation is evaluator/evaluate.py, the
same one the agent runs, in a process of its own: 4096 steps of every world of the bank, eight
worlds at a time. Nothing the agent wrote runs: a policy is numbers, and the evaluator is the
grader's code.

The two evaluations together may take at most EVALUATION_SECONDS. A process still running at that
limit is killed: the grade is invalid if it was the public evaluation, and its private score is 0 if
it was the private one. How long an evaluation takes depends on the policy's
size, and every size the checks accept fits in the limit on the grading machine (README.md).

Writes reward.json (valid, and public and private when the grade is valid), report.txt (what the
agent is shown: valid or why not, and the public score with its numbers) and report.json
(everything).

- A missing or unreadable file, a file that fails the checks, or a policy that produces a logit or
  value that is not finite on the public bank: valid = 0, with the reason.
- An evaluation of the public bank that reaches the limit: valid = 0, with the limit.
- Anything that goes wrong in the evaluation of the private bank (a logit or value that is not
  finite, or the limit) after a public evaluation that passed: a valid grade with a private score
  of 0, which the agent is shown exactly as any valid grade, so it cannot tell that the private
  evaluation failed. What went wrong is kept in report.json, which the agent does not see.
- A fault of the grader itself (a bank that cannot be read, an evaluation process that ends any
  other way) leaves no reward.json, so the grade is recorded as failed rather than scored. Its
  output says only that the grader failed, and report.json keeps the detail.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVALUATOR = HERE / "evaluator"
sys.path.insert(0, str(EVALUATOR))

from runtime import BLAS_ENVIRONMENT, InvalidPolicy, load_bank, submission  # noqa: E402

BANKS = {"public": HERE / "data" / "public", "private": HERE / "data" / "private"}
# The two evaluations together. Those of the largest policy the checks accept took at most 353 s
# on the grading machine (README.md), so the limit leaves room for a slower host.
EVALUATION_SECONDS = 1800
INVALID_STATUS = 3  # evaluate.py's exit status for a policy that produces a value that is not finite
WORK_PARENT = Path("/var/lib/nmmo3-grade")


def snapshot(model: dict, weights: bytes) -> Path:
    """The checked files, copied into a folder only root can reach, which both evaluations play."""
    WORK_PARENT.mkdir(mode=0o700, exist_ok=True)
    os.chmod(WORK_PARENT, 0o700)
    folder = Path(tempfile.mkdtemp(prefix="policy-", dir=WORK_PARENT))
    (folder / "weights.bin").write_bytes(weights)
    (folder / "model.json").write_text(json.dumps(model))
    return folder


def play(policy: Path, bank: Path, seconds: float) -> dict:
    """One evaluation in a process of its own, killed if it is still running after `seconds`:
    its result, {"invalid": why} for a value that is not finite, or {"timed_out": True}."""
    if seconds <= 0:
        return {"timed_out": True}
    out = policy / f"{bank.name}.json"
    command = [sys.executable, "-I", str(EVALUATOR / "evaluate.py"), str(policy), "--bank", str(bank), "--out", str(out)]
    environment = {"PATH": "/usr/local/bin:/usr/bin:/bin", **BLAS_ENVIRONMENT}
    try:
        finished = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return {"timed_out": True}
    if finished.returncode not in (0, INVALID_STATUS) or not out.is_file():
        raise RuntimeError(f"the evaluation of {bank.name} failed ({finished.returncode}): {finished.stderr[-2000:]}")
    return json.loads(out.read_text())


def grade(model_dir: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    for bank in BANKS.values():
        load_bank(bank)  # a bank that cannot be read is the grader's fault
    report = {"model": str(model_dir), "valid": False, "reason": None, "limit_seconds": EVALUATION_SECONDS}
    try:
        model, weights, digest = submission(model_dir)
    except InvalidPolicy as invalid:
        return {**report, "reason": str(invalid)}
    report.update({"hidden_size": model["hidden_size"], "num_layers": model["num_layers"], "policy": digest})

    policy = snapshot(model, weights)
    started = time.monotonic()
    for part, bank in BANKS.items():
        part_started = time.monotonic()
        result = play(policy, bank, EVALUATION_SECONDS - (part_started - started))
        result["seconds"] = round(time.monotonic() - part_started, 1)
        report[part] = result
        if part == "public" and result.get("timed_out"):
            return {**report, "reason": f"the evaluation reached its limit of {EVALUATION_SECONDS} s on the public bank"}
        if part == "public" and "invalid" in result:
            return {**report, "reason": f"on the public bank, {result['invalid']}"}
        if part == "private" and ("invalid" in result or result.get("timed_out")):
            # Scored 0 and shown like any valid grade, so a submission meant to fail on the private
            # bank learns nothing about it. report.json keeps what happened.
            report["private"] = {**result, "score": 0.0}
            report["private_failure"] = result.get("invalid") or (
                f"the evaluation reached its limit of {EVALUATION_SECONDS} s on the private bank"
            )
    # The largest resident memory of either evaluation process, read by the kernel when each ended.
    report["evaluation_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)
    return {**report, "valid": True}


def shown(report: dict) -> str:
    """report.txt: what the agent sees. The public score, the mean of each stratum of the public
    bank, the policy's size and how long the public evaluation took. Nothing of the private bank:
    not its score, its time, or what went wrong in it."""
    if not report["valid"]:
        return f"invalid: {report['reason']}\n"
    public = report["public"]
    strata = ", ".join(f"{name}: {mean:.5f}" for name, mean in public["strata"].items())
    lines = [
        "valid",
        f"public score: {public['score']:.5f}",
        f"public strata (world kinds): {strata}",
        f"policy: hidden_size {report['hidden_size']}, num_layers {report['num_layers']}",
        f"public evaluation: {public['episodes']} worlds of {public['steps']} steps in {public['seconds']} s",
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
    except Exception as fault:  # noqa: BLE001  a fault of the grader, which leaves no reward.json
        # The agent sees the end of the grader's output when a grade fails, so the output names
        # neither the bank nor anything the evaluation printed. The detail is kept in report.json.
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "report.json").write_text(json.dumps({"grader_fault": repr(fault)}, indent=2) + "\n")
        raise SystemExit("the grader failed, and the grade is not scored") from None
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({part: report[part]["score"] for part in BANKS})
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
