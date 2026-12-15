#!/usr/bin/env python3
"""Grade predictions of the test images' cells: check /app/results/predictions.csv with
metric.py's validate_submission, then score it on the public and the private test images.

    python3 /tests/grade.py [--predictions /app/results/predictions.csv] [--out /logs/verifier]

Writes report.json (everything, each group's scores on both parts included), report.txt (what the
agent is shown: valid or why not, the public score, the public score of each group of images and the
counts) and reward.json (valid, and public and private when the file is valid). A missing file, a symbolic link or a file that fails the checks is a grade
with valid = 0 and its reason. A fault of the grader itself raises before reward.json is written,
so the grade is recorded as failed rather than scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

MASKS = HERE / "held_out" / "test_masks.csv"
PARTS = ("public", "private")
ERRORS_SHOWN = 20  # how many of an invalid file's problems report.txt lists


def load_parts(path: Path) -> dict[str, str]:
    """Each test image's part, public or private."""
    with open(path, newline="") as handle:
        return {row["id"]: row["part"] for row in csv.DictReader(handle)}


def grade(predictions: Path) -> dict:
    """The whole grade, as report.json keeps it. The image sizes come from the held-out masks, so a
    grade needs no image data."""
    truth, dims, groups = metric.load_labels(MASKS)
    parts = load_parts(MASKS)
    if set(parts.values()) != set(PARTS) or len(dims) != 256:
        raise RuntimeError(f"{MASKS} does not hold the 256 test images in two parts")
    report = {"predictions": str(predictions), "valid": False, "reason": None}

    if predictions.is_symlink():
        return {**report, "reason": f"{predictions} is a symbolic link"}
    if not predictions.is_file():
        return {**report, "reason": f"there is no {predictions}"}
    predicted, errors = metric.validate_submission(predictions, dims)
    if errors:
        return {**report, "reason": "predictions.csv fails the checks", "errors": errors}

    scores = {}
    images = {}
    group_images = {}
    for part in PARTS:
        images[part] = sorted(image for image in dims if parts[image] == part)
        scores[part] = metric.score_images(images[part], truth, predicted, dims)
        for group in sorted(set(groups.values())):
            in_group = [image for image in images[part] if groups[image] == group]
            scores[f"{part}_{group}"] = metric.score_images(in_group, truth, predicted, dims)
            group_images[f"{part}_{group}"] = len(in_group)
    counts = {
        "public_images": len(images["public"]),
        "private_images": len(images["private"]),
        "images": len(dims),
        "instances": sum(len(rles) for rles in predicted.values()),
        "group_images": group_images,
    }
    return {**report, "valid": True, "scores": scores, "counts": counts}


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with no private number in it. The public score pools the
    cells of every group, so the groups with the most cells decide it: each group's own public
    score is listed to show where a method falls short."""
    if not report["valid"]:
        errors = report.get("errors", [])
        lines = [f"invalid: {report['reason']}", *(f"  {error}" for error in errors[:ERRORS_SHOWN])]
        if len(errors) > ERRORS_SHOWN:
            lines.append(f"  and {len(errors) - ERRORS_SHOWN:,} more")
        return "\n".join(lines) + "\n"

    counts = report["counts"]
    scores = report["scores"]
    lines = [
        "valid",
        f"public score: {scores['public']:.5f} (on the {counts['public_images']} public test images)",
        "the same score on each group's public images alone:",
    ]
    for name, image_count in sorted(counts["group_images"].items()):
        part, group = name.split("_", 1)
        if part == "public":
            lines.append(f"  {group}  {scores[name]:.5f}  ({image_count} images)")
    lines.append(f"instances predicted: {counts['instances']:,} in {counts['images']} test images")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("/app/results/predictions.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.predictions)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({part: report["scores"][part] for part in PARTS})
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
