#!/usr/bin/env python3
"""Grade predicted structure factors: check /app/results/predictions.csv with metric.py, then
score every column against its held-out measurements, on the public and the private part.

    python3 /tests/grade.py [--predictions /app/results/predictions.csv] [--out /logs/verifier]

Writes report.json (everything: each column's R_chi, the parts, each family), report.txt (what the
agent is shown: valid or why not, and the public score) and
reward.json (valid, and public and private when the file is valid). A file that is missing, is
not a regular file or fails the checks is a grade with valid = 0 and its reasons. A fault of the
grader itself raises before reward.json is written, so the grade is recorded as failed rather
than scored.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

DATA = HERE / "data"
PARTS = ("public", "private")


def copy_regular_file(path: Path) -> tuple[Path | None, str | None]:
    """A private copy of the predictions, read through a descriptor that follows no link and does
    not wait on a pipe, or the reason there is none."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, f"there is no {path}"
    except OSError as error:
        if os.path.islink(path):
            return None, f"{path} is a symbolic link"
        return None, f"{path} cannot be opened ({type(error).__name__})"
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            return None, f"{path} is not a regular file"
        if status.st_size > metric.MAX_BYTES:
            return None, f"{path} has {status.st_size} bytes, more than {metric.MAX_BYTES}"
        chunks, size = [], 0
        while size <= metric.MAX_BYTES:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        content = b"".join(chunks)
    finally:
        os.close(descriptor)
    if len(content) > metric.MAX_BYTES:
        return None, f"{path} has more than {metric.MAX_BYTES} bytes"
    copy = Path(tempfile.mkdtemp(prefix="grade-")) / "predictions.csv"
    copy.write_bytes(content)
    return copy, None


def grade(predictions: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    report = {"predictions": str(predictions), "valid": False, "reason": None}
    copy, reason = copy_regular_file(predictions)
    if reason:
        return {**report, "reason": reason}
    try:
        predicted = metric.read_predictions(copy)
    except metric.InvalidPredictions as invalid:
        return {**report, "reason": "predictions.csv fails the checks", "errors": invalid.errors}

    held_out = json.loads((DATA / "measured.json").read_text())
    columns = {}
    for column, family in metric.COLUMNS.items():
        values = []
        for name in held_out["measurements"][column]:
            k, s = metric.read_curve(DATA / name)
            values.append(metric.r_chi(k, s, predicted[column], metric.KMAX[family]))
        columns[column] = {
            "family": family,
            "part": held_out["parts"][column],
            "r_chi": round(float(sum(values) / len(values)), 6),
            "r_chi_by_measurement": [round(value, 6) for value in values],
        }
    r_by_column = {column: entry["r_chi"] for column, entry in columns.items()}
    parts = {}
    for part in PARTS:
        chosen = [column for column, entry in columns.items() if entry["part"] == part]
        families = sorted({metric.COLUMNS[c] for c in chosen}, key=metric.FAMILIES.index)
        parts[part] = {
            "score": round(metric.score(r_by_column, chosen), 6),
            "families": {
                family: round(metric.score(r_by_column, [c for c in chosen if metric.COLUMNS[c] == family]), 6)
                for family in families
            },
            "columns": len(chosen),
        }
    return {
        **report,
        "valid": True,
        "public": parts["public"],
        "private": parts["private"],
        "all_columns": round(metric.score(r_by_column, list(columns)), 6),
        "columns": columns,
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees. The public score alone: no column's own R_chi, and
    nothing of the private columns."""
    if not report["valid"]:
        errors = [f"  {error}" for error in report.get("errors", [])]
        return "\n".join([f"invalid: {report['reason']}", *errors]) + "\n"
    return f"valid\npublic score: {report['public']['score']:.5f} (mean R_chi of the 16 zas columns, lower is better)\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("/app/results/predictions.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.predictions)
    report["grade_seconds"] = round(time.time() - started, 2)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({part: report[part]["score"] for part in PARTS})
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
