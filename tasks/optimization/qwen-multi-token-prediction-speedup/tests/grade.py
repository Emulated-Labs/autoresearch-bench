#!/usr/bin/env python3
"""Grade the decoder in /app/mtpspec: measure it on the public and the private prompts with
benchmark/measure.py, and write the reward and the report.

    python3 /tests/grade.py [--decoder /app/mtpspec] [--out /logs/verifier]

measure.py does the judging: its checks (build, load, fidelity, budget), each prompt's speed,
peak memory and score, and the score of each pool, the geometric mean over its eight prompts.
The public score is the public pool's and the private score is the private pool's. The two
pools share no prompt and no timed run, so the private score is a measurement of its own. The
public pool is decoded first in every grade and the private pool always last.

Writes reward.json (valid, and when the grade is valid public and private, and the public pool's
tokens per second and peak GPU memory apart: public_measurements), report.txt (what
the agent is shown), report.json (the verdict and the per-prompt detail, as measure.py wrote
them) and measure.log (what measure.py printed). Three outcomes:

- Valid: every check passed on the build and the public pool. The reward has both scores, and the
  private score is 0 when a check failed on the private pool. A prompt with a token off
  the model's choice does not fail a check: it is scored at the serial rate (measure.py), and the
  report names the public prompts that were and counts the private ones.
- Invalid: there is no folder to grade, or a check failed on the build or the public pool. valid = 0
  and there is no score.
- Failed: measure.py could not do its job (the machine is not one a grade runs on, the starting
  decoder no longer reproduces its own reference outputs, a process of the grader's own
  failed). This raises before reward.json is written, so the grade is recorded as failed and
  the submission can be sent again.

The agent is shown report.txt, and the end of this script's output when a grade fails. Neither
holds anything the decoder said in its own words: the decoder has seen the prompts, so its
words could carry them out. Of the private prompts the report has one line, which says that
they passed, that they failed or that they were not decoded. It is the same sentence however
they failed, because the decoder chooses how it fails. The decoder's words and the way the
private prompts failed are kept in report.json and measure.log, which the agent never sees.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEASURE = HERE / "benchmark" / "measure.py"
PUBLIC_PROMPTS = HERE / "graded_prompts" / "public"
PRIVATE_PROMPTS = HERE / "graded_prompts" / "private"
CALIBRATION = json.loads((HERE / "benchmark" / "calibration.json").read_text())
# Where a grade keeps its working files (the image makes it, root's and closed to writing by
# others). Not /tmp: the decoder's process runs under another account, and where a container's
# /tmp has no sticky bit that account could move the grader's files away and put its own there.
WORK_FOLDER = Path("/grading")
GATES = ("build", "load", "fidelity", "budget")
# What the report says of the private prompts. One sentence for every way they can fail.
PRIVATE_LINES = {
    "passed": "private prompts: every check passed",
    "failed": "private prompts: FAILED, so the private score is 0 (a check failed on the private prompts, and a grade does not say which or how)",
    "not run": "private prompts: not decoded, because a check failed before them",
}
VENUE_REJECTED = 75  # measure.py's exit status for a machine a grade may not run on


def measure(decoder: Path, log: Path) -> tuple[dict, dict]:
    """measure.py's verdict and its per-prompt detail for the tree, on both pools of prompts."""
    work = Path(tempfile.mkdtemp(prefix="grade-", dir=WORK_FOLDER))
    verdict_file = work / "verdict.json"
    command = [
        sys.executable,
        str(MEASURE),
        "--src",
        str(decoder),
        "--out",
        str(verdict_file),
        "--pool-dir",
        str(PUBLIC_PROMPTS),
        "--private-pool-dir",
        str(PRIVATE_PROMPTS),
        "--work-dir",
        str(WORK_FOLDER),
    ]
    with open(log, "wb") as handle:
        finished = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=work, check=False)

    verdict = json.loads(verdict_file.read_text()) if verdict_file.is_file() else {}
    if finished.returncode != 0 or "infra" in verdict or "gates" not in verdict:
        # measure.py's own words for what went wrong, never its log: the log has the decoder's.
        reason = verdict.get("infra") or f"measure.py exited with status {finished.returncode} and no verdict"
        if finished.returncode == VENUE_REJECTED:
            reason = f"this machine is not one a grade runs on ({reason}): send the submission again"
        raise RuntimeError(reason)

    detail_file = work / "perf-metrics.json"
    detail = json.loads(detail_file.read_text()) if detail_file.is_file() else {}
    return verdict, detail


def grade(decoder: Path, log: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    report = {"decoder": str(decoder), "valid": False, "reason": None}
    if decoder.is_symlink() or not decoder.is_dir():
        return {**report, "reason": f"there is no folder {decoder}"}

    verdict, detail = measure(decoder, log)
    valid = bool(verdict["valid"])
    scores = {"public": None, "private": None}
    if valid:
        scores = {"public": round(float(verdict["task_score"]), 5), "private": round(float(verdict["private_score"]), 5)}
    return {**report, "valid": valid, **scores, "verdict": verdict, "detail": detail}


def public_measurements(verdict: dict) -> dict[str, float]:
    """The public pool's speed and memory apart, beside its score: the geometric mean of the
    prompts' tokens per second (before the memory factor) and the highest peak GPU memory of any
    prompt, in GB. Both are in the report the agent is shown, so the reward adds nothing it does
    not see. Empty when a prompt has no speed or no peak."""
    axes = verdict.get("axes") or []
    speeds = [axis["speed"] for axis in axes if axis.get("speed")]
    peaks = [axis["mem"] for axis in axes if axis.get("mem")]
    if not axes or len(speeds) != len(axes) or len(peaks) != len(axes):
        return {}

    tokens_per_second = math.exp(sum(math.log(speed) for speed in speeds) / len(speeds))
    return {
        "public_tokens_per_second": round(tokens_per_second, 4),
        "public_peak_gb": round(max(peaks) / 1e9, 3),
    }


def gigabytes(byte_count: int | None) -> str:
    return "unknown" if not byte_count else f"{byte_count / 1e9:.2f} GB"


def shown(report: dict) -> str:
    """report.txt: what the agent sees. The public prompts' numbers and each check's verdict on
    them, one line on the private prompts, and how fast this machine decodes serially."""
    if "verdict" not in report:
        return f"invalid: {report['reason']}\n"

    verdict = report["verdict"]
    lines = [f"valid\npublic score: {report['public']:.5f}"] if report["valid"] else ["invalid: a check failed, so there is no score"]

    lines += ["", "checks (the build, and the public prompts):"]
    for name in GATES:
        gate = verdict["gates"].get(name)
        if gate is None:
            lines.append(f"  [not reached] {name}")
        else:
            message = f": {gate['msg']}" if gate.get("msg") else ""
            lines.append(f"  [{'ok' if gate['ok'] else 'FAILED'}] {name}{message}")
    private = verdict.get("private")
    if private is not None:
        state = "not run" if not private["ran"] else ("passed" if private["ok"] else "failed")
        lines.append(f"  {PRIVATE_LINES[state]}")
    fallbacks = verdict.get("fallbacks") or []
    if fallbacks:
        lines.append(f"  public prompts scored at the serial rate (a token off the model's choice): {', '.join(fallbacks)}")

    prompts = verdict.get("axes") or []
    if prompts:
        lines += ["", "public prompts (tokens per second, peak GPU memory, score):"]
    for prompt in prompts:
        if prompt["speed"] is None:
            lines.append(f"  {prompt['id']:<18} {prompt['msg']}")
            continue
        problem = "" if prompt["ok"] else f"   FAILED: {prompt['msg']}"
        if prompt.get("fallback"):
            problem = f"   at the serial rate: {prompt['msg']}"
        lines.append(
            f"  {prompt['id']:<18} {prompt['speed']:8.2f} tok/s   {gigabytes(prompt['mem']):>9}   "
            f"score {prompt['score']:.2f}{problem}"
        )

    serial = verdict["detail"].get("serial_control")
    if serial:
        low, high = CALIBRATION["serial_band_ms"]
        lines += [
            "",
            f"serial decoding on this machine (never scored): {serial['tokens_per_s']:.2f} tok/s on "
            f"{serial['prompt']}, {serial['ms_per_token']} ms per token (a grade runs only on a machine "
            f"between {low} and {high} ms)",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", type=Path, default=Path("/app/mtpspec"))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier")))
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    report = grade(arguments.decoder, arguments.out / "measure.log")

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(public=report["public"], private=report["private"])
        reward.update(public_measurements(report["verdict"]))
    text = shown(report)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (arguments.out / "report.txt").write_text(text)
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
