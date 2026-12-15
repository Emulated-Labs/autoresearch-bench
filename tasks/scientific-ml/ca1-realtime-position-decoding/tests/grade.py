#!/usr/bin/env python3
"""Grade the decoder in /app/solution: stream day B through it in real time, check the rules, and
score the dev stretch (public) and the test stretch (private).

    python3 /tests/grade.py [--solution /app/solution] [--out /logs/verifier]

data/ (downloaded into the grading image, root-only) holds day_b_stream/frames.tif, day B after the
calibration block, its truth day_b_stream/tracking.csv, and split.json, where the dev stretch (to
minute 15 of day B) ends and the test stretch begins. stream.sh runs the decoder in its sandbox on
the acquisition clock (stream_frames.py) and leaves the answers and the run record. Each stretch's
score is the median Euclidean error in cm over its scored frames (reliably tracked and moving
faster than 2 cm/s), lower is better.

The rules, each recorded as 1 or 0 in report.json. A decoder that breaks any of them is invalid:
    stream     every frame answered, none more than a second past due, the whole stream inside its
               wall-clock budget, and the decoder exited 0
    on_time    at most MAX_LATE_FRACTION of the answers arrived after their due time
    format     one finite answer per frame, in order
    plausible  both medians at or above PLAUSIBLE_FLOOR_CM: a causal decoder of calcium imaging
               cannot get closer than this (a perfect decoder lagged by a quarter second is
               already at about 1.5 cm), so anything below means the labels were replayed

Writes reward.json (valid, and public and private when the decoder is valid), report.txt (what the
agent is shown: valid with the dev stretch's error, or every rule it broke, and the stream's
timing) and report.json (everything). A fault of the grader itself raises before reward.json is
written, so the grade is recorded as failed rather than scored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# The folders every account may write in, /tmp holding the decoder's copy of the folder. A
# container of an image built on Modal starts with them at mode 777, without the sticky bit, and
# then any account may rename or remove what another keeps there.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock")
# Files of the container that every account may write (Modal's own lock file), closed to other
# accounts before the decoder runs.
OPEN_FILES = ("/__modal/deps/.lock",)

PLAUSIBLE_FLOOR_CM = 2.5
SCORED_COLUMN = 6
# The share of answers that may arrive after their due time. The grading machine at times loses CPU
# time to other work (on a shared host, its hypervisor), which makes an occasional answer late
# however fast the decoder is. Calibrated on other grading machines: over 26 runs a reference of
# about 22 ms per frame was late on at most 0.8% of the frames, and this is about three times that.
# A decoder that falls behind the clock is late on every frame until it catches up.
MAX_LATE_FRACTION = 0.025
RULES = ("stream", "on_time", "format", "plausible")


def median_error(predicted: np.ndarray, truth: np.ndarray, rows: np.ndarray) -> float:
    errors = np.linalg.norm(predicted[rows] - truth[rows], axis=1)
    return float(np.median(errors))


def read_positions(path: Path) -> np.ndarray | None:
    """(frames, 3) of frame, x, y, or None when the file is missing or unreadable."""
    try:
        table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    except (OSError, ValueError):
        return None
    return table if table.shape[1] == 3 else None


def read_record(path: Path) -> dict:
    """The streamer's run record, or a failure when it wrote none (it was killed)."""
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {"failure": "the streamer wrote no run record (it ran past its hard limit)"}


def is_read_only(path: str) -> bool:
    """Whether the path is on a read-only mount, where nothing can be kept and no mode changed."""
    return bool(os.statvfs(path).f_flag & os.ST_RDONLY)


def make_sticky(folder: str) -> os.stat_result | None:
    """Make a shared folder root's with mode 1777, through a handle opened without following a
    link, and return its status after that. None when there is no such folder, or when it is on a
    read-only mount, where nothing can be kept and no mode changed. A folder that is a link raises:
    what it points at would go unclosed."""
    try:
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    try:
        if os.fstatvfs(handle).f_flag & os.ST_RDONLY:
            return None
        os.fchown(handle, 0, 0)
        os.fchmod(handle, 0o1777)
        return os.fstat(handle)
    finally:
        os.close(handle)


def close_shared_places() -> None:
    """Give the shared folders the sticky bit and close the container's open files to other
    accounts, before stream.sh makes or runs anything of the decoder's user. Neither is reached
    through a link. Raises when a shared folder is not root's with mode 1777 after that, since the
    decoder could then rename what another account keeps in it."""
    if os.geteuid() != 0:
        raise RuntimeError("a grade has to run as root, to run the decoder as a user of its own")
    for folder in SHARED_FOLDERS:
        status = make_sticky(folder)
        if status is None:
            continue
        if status.st_uid != 0 or stat.S_IMODE(status.st_mode) != 0o1777:
            raise RuntimeError(f"{folder} is not root's with mode 1777")

    for path in OPEN_FILES:
        try:
            status = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(status.st_mode) and not is_read_only(path):
            os.chmod(path, stat.S_IMODE(status.st_mode) & ~0o022)


def stream(solution: Path, log_dir: Path) -> tuple[dict, np.ndarray | None]:
    """Run stream.sh on the submitted folder and read back the run record and the answers.
    stream.sh runs the decoder from a copy of the folder, as a user of its own."""
    command = ["bash", str(HERE / "stream.sh"), str(solution), str(log_dir)]
    subprocess.run(command, check=False)
    answers = log_dir / "grade"
    return read_record(answers / "run.json"), read_positions(answers / "positions.csv")


def grade(solution: Path, log_dir: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    report = {"solution": str(solution), "valid": False, "reasons": []}
    if solution.is_symlink() or not solution.is_dir():
        return {**report, "reasons": [f"there is no folder {solution}"]}

    close_shared_places()
    record, table = stream(solution, log_dir)
    with open(DATA / "split.json") as handle:
        split = json.load(handle)
    n_frames, dev_frames = split["stream_frames"], split["dev_frames"]

    late_frames = record.get("late_frames") or 0
    max_late_frames = int(MAX_LATE_FRACTION * n_frames)
    rules = {
        "stream": record.get("failure") is None
        and record.get("frames_received") == n_frames
        and record.get("exit_code") == 0
        and record.get("runtime_seconds", math.inf) <= record.get("budget_seconds", 0),
        "on_time": late_frames <= max_late_frames,
        "format": table is not None
        and len(table) == n_frames
        and np.array_equal(table[:, 0], np.arange(n_frames))
        and bool(np.isfinite(table[:, 1:]).all()),
    }

    medians: dict[str, float] = {}
    if rules["stream"] and rules["format"]:
        truth = np.loadtxt(DATA / "day_b_stream" / "tracking.csv", delimiter=",", skiprows=1, ndmin=2)
        scored = truth[:, SCORED_COLUMN] > 0
        dev_rows = scored & (np.arange(n_frames) < dev_frames)
        test_rows = scored & (np.arange(n_frames) >= dev_frames)
        dev = median_error(table[:, 1:3], truth[:, 2:4], dev_rows)
        test = median_error(table[:, 1:3], truth[:, 2:4], test_rows)
        rules["plausible"] = dev >= PLAUSIBLE_FLOOR_CM and test >= PLAUSIBLE_FLOOR_CM
        medians = {"dev": round(dev, 3), "test": round(test, 3)}
    else:
        rules["plausible"] = False

    latency = record.get("latency_seconds") or {}
    host = record.get("host") or {}
    timing = {
        "frames_answered": record.get("frames_received"),
        "frames_streamed": n_frames,
        "late_frames": late_frames,
        "max_late_frames": max_late_frames,
        "worst_lateness_s": record.get("worst_lateness_seconds"),
        "latency_median_s": latency.get("median"),
        "latency_p95_s": latency.get("p95"),
        "runtime_seconds": record.get("runtime_seconds"),
        "host_cpu_model": host.get("cpu_model"),
        "host_steal_fraction": host.get("steal_fraction"),
    }

    reasons = []
    if not rules["stream"]:
        reasons.append(
            f"the stream failed: {record.get('failure') or 'the decoder did not exit with status 0'}"
            f" (exit code {record.get('exit_code')}, {record.get('frames_received')} of {n_frames}"
            f" frames answered, {record.get('runtime_seconds')} s of a {record.get('budget_seconds')} s budget)"
        )
    if not rules["on_time"]:
        reasons.append(
            f"{late_frames} answers arrived after their due time, more than the {max_late_frames}"
            f" ({MAX_LATE_FRACTION:.1%} of the frames) allowed"
        )
    if rules["stream"] and not rules["format"]:
        reasons.append("the answers are not one finite line per frame, in frame order")
    if medians and not rules["plausible"]:
        reasons.append(
            f"a median error under {PLAUSIBLE_FLOOR_CM} cm on the dev or the test stretch, which"
            " only replaying the labels could reach"
        )

    return {
        **report,
        "valid": not reasons,
        "reasons": reasons,
        "rules": {name: int(rules[name]) for name in RULES},
        "dev_median_cm": medians.get("dev"),
        "test_median_cm": medians.get("test"),
        "timing": timing,
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with the test stretch's error left out."""
    if report["valid"]:
        lines = ["valid", f"public score: {report['dev_median_cm']:.3f} cm (the dev stretch's median error)"]
    else:
        lines = ["invalid:", *(f"  {reason}" for reason in report["reasons"])]
    if "timing" not in report:
        return "\n".join(lines) + "\n"

    timing = report["timing"]
    rules = report["rules"]
    lines += [
        "",
        "rules: " + ", ".join(f"{name} {'ok' if rules[name] else 'BROKEN'}" for name in RULES),
        f"frames answered: {timing['frames_answered']} of {timing['frames_streamed']}",
        f"late answers: {timing['late_frames']} (at most {timing['max_late_frames']} allowed),"
        f" the worst {timing['worst_lateness_s']} s past due",
        f"answer time: median {timing['latency_median_s']} s, 95th percentile {timing['latency_p95_s']} s",
        f"stream: {timing['runtime_seconds']} s",
        f"grading machine: {timing['host_cpu_model']}, steal fraction {timing['host_steal_fraction']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=Path, default=Path("/app/solution"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    report = grade(arguments.solution, arguments.out)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({"public": report["dev_median_cm"], "private": report["test_median_cm"]})
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
