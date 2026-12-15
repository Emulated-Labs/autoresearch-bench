"""Grade /app/solver: build it, run it on fresh instances, and score the energy of the spins it
returns.

Every instance has a seed of its own from the operating system's random source, drawn in this
grade, and its couplings are made from it just before its call. The calls run in a shuffled order,
and a call sees only its instance, its size and its seconds.
reward.json holds valid, and public and private when valid: both are the one score, the mean
energy per spin over every instance of the grade, since nothing is held out. report.txt, which the
agent sees, holds the score and every instance's seed and result. A failure of the solver is an
invalid grade with its reason. A failure of the grader raises and leaves no reward.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import statistics
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark"))
from instances import PER_SIZE, SIZES, draw
from measure import build, call
from sandbox import ACCOUNT, OUT_OF_TIME, SubmissionError, initialize, open_folders, set_deadline, time_left, work_folder

# Everything the solver's commands and the removal of what they leave may take in one grade: the
# build's 300 seconds and the calls' 288, with the rest for the cleanup. A grade that gets there is
# invalid, well inside [verifier] timeout_sec.
GRADE_SECONDS = 1500


def plan() -> list[dict]:
    """Every call of the grade, in a shuffled order."""
    calls = [dict(size=size, seconds=seconds, seed=secrets.randbits(64))
             for size, seconds in SIZES for _ in range(PER_SIZE)]
    secrets.SystemRandom().shuffle(calls)
    return calls


def score_lines(calls: list[dict], score: float) -> list[str]:
    lines = ["Score: %.6f, the mean energy per spin over %d instances (lower is better)."
             % (score, len(calls))]
    for size, seconds in SIZES:
        rows = [item for item in calls if item["size"] == size]
        lines.append("L=%d (%d spins, %g seconds a call): mean energy per spin %.6f over %d instances, "
                     "longest call %.3f seconds." % (size, size**3, seconds,
                                                     statistics.mean(row["energy_per_spin"] for row in rows),
                                                     len(rows), max(row["seconds"] for row in rows)))
    lines.append("Each instance (L, seed, energy per spin, seconds):")
    for item in calls:
        lines.append("%d %d %.6f %.3f" % (item["size"], item["seed"], item["energy_per_spin"], item["seconds"]))
    return lines


def grade(source: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o700)
    # A retry must not inherit a score from an earlier attempt.
    (output / "reward.json").unlink(missing_ok=True)
    initialize()
    set_deadline(GRADE_SECONDS)
    calls = plan()
    detail = dict(cpuinfo=Path("/proc/cpuinfo").read_text(), cpus=len(os.sched_getaffinity(0)),
                  open_folders=open_folders(), calls=calls)
    text = []
    phase = "build"
    try:
        with work_folder(ACCOUNT, "solver-") as directory:
            tree, times, detail["build"] = build(source, directory, ACCOUNT)
            text.append("Build: %s." % ("build.sh ran in %.1f seconds" % detail["build"]["seconds"]
                                         if detail["build"]["build_script"] else "no build.sh"))
            phase = "calls"
            for item in calls:
                if time_left() < item["seconds"]:
                    raise SubmissionError(OUT_OF_TIME)
                try:
                    item.update(call(tree, times, item["size"], draw(item["size"], item["seed"]),
                                     item["seconds"], ACCOUNT))
                except SubmissionError as exc:
                    item.update(error=str(exc), stderr="")
                if "error" in item:
                    raise SubmissionError(
                        "the call on the instance L=%d, seed %d failed: %s. The end of its "
                        "standard error:\n%s" % (item["size"], item["seed"], item["error"], item["stderr"]))
        score = statistics.mean(item["energy_per_spin"] for item in calls)

        # Nothing is held out, so the one score is both the public and the private one.
        reward = dict(valid=1, public=score, private=score)
        text.append("Valid: every call returned one spin of +1 or -1 for each site within its time.")
        text.extend(score_lines(calls, score))
    except SubmissionError as exc:
        reward = dict(valid=0)
        detail.update(failed_phase=phase, error=str(exc))
        text.append("Invalid: %s" % exc)
    detail["reward"] = reward
    (output / "report.json").write_text(json.dumps(detail, indent=2) + "\n")
    (output / "report.txt").write_text("\n".join(text) + "\n")
    # Written last, and only after a completed grade. Grader faults propagate.
    (output / "reward.json").write_text(json.dumps(reward) + "\n")
    return reward


if __name__ == "__main__":
    log_dir = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    try:
        reward = grade(Path("/app/solver"), log_dir)
    except Exception:
        # The traceback goes to report.json, and the output ends with it.
        log_dir.mkdir(parents=True, exist_ok=True)
        error = traceback.format_exc()
        (log_dir / "report.json").write_text(json.dumps(dict(grader_error=error)) + "\n")
        sys.exit("the grader failed\n" + error)
    print("valid" if reward["valid"] else "invalid")
