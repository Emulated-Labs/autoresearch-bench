#!/usr/bin/env python3
"""Grade predictions of the graded movie's neurons: check /app/results/predictions.npz with
metric.py's read_predictions, then score it against the movie's true cells on the public and the
private part.

    python3 /tests/grade.py [--predictions /app/results/predictions.npz] [--out /logs/verifier]

Writes report.json (everything: the public part, the private part and the whole frame), report.txt
(what the agent is shown: valid or why not, and the public part's totals) and reward.json (valid,
and public and private when the file is valid). A missing file, a symbolic link or a file that
fails the checks is a grade with valid = 0 and its reasons. A fault of the grader itself raises
before reward.json is written, so the grade is recorded as failed rather than scored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

GROUND_TRUTH = HERE / "data" / "test" / "ground_truth"
PARTS = ("public", "private")


def breakdown(part: metric.ScoreReport) -> dict:
    """One part's score and the diagnostics beside it, as report.json keeps them."""
    return {
        "score": round(part.score, 5),
        "precision": round(part.precision_q, 5),
        "recall": round(part.recall_q, 5),
        "credit_sum": round(part.credit_sum, 5),
        "detection": {
            "precision": round(part.detection_precision, 5),
            "recall": round(part.detection_recall, 5),
            "f1": round(part.detection_f1, 5),
        },
        "cells": {
            "required": part.required_cells,
            "optional": part.optional_cells,
            "predicted": part.submitted,
            "matched": part.matched_required,
            "matched_optional": part.matched_optional,
            "false_positives": part.false_positives,
            "missed": part.missed,
        },
        "footprints": {
            "mean_iou": round(part.mean_iou, 5),
            "mean_cosine": round(part.mean_cosine, 5),
        },
        "traces": {
            "mean_correlation": round(part.mean_trace_corr, 5),
            "mean_correlation_highpass": round(part.mean_trace_corr_highpass, 5),
        },
        "recall_by_pnr": {key: list(counts) for key, counts in part.recall_by_pnr.items()},
    }


def grade(predictions: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    report = {"predictions": str(predictions), "valid": False, "reason": None}

    if predictions.is_symlink():
        return {**report, "reason": f"{predictions} is a symbolic link"}
    if not predictions.is_file():
        return {**report, "reason": f"there is no {predictions}"}
    try:
        footprints, traces = metric.read_predictions(predictions)
    except metric.InvalidPredictions as invalid:
        return {**report, "reason": "predictions.npz fails the checks", "errors": invalid.errors}

    result = metric.score_predictions(GROUND_TRUTH, footprints, traces)
    return {
        **report,
        "valid": True,
        "neurons": len(footprints),
        "alignment_shift_dy_dx": list(result.alignment_shift),
        "public": breakdown(result.public),
        "private": breakdown(result.private),
        "whole_frame": breakdown(result),
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees. The public part's score and the totals it is made from
    (the counts and the summed credit), which say whether detection or the traces fall short.
    It holds no number of any one neuron or cell: no footprint overlap, no breakdown by the
    cells' signal strength, and no line for the alignment shift. Every number here is made from
    the public part's cells alone (metric.py, step 1), so none of them can carry anything about
    a private cell."""
    if not report["valid"]:
        errors = [f"  {error}" for error in report.get("errors", [])]
        return "\n".join([f"invalid: {report['reason']}", *errors]) + "\n"

    public = report["public"]
    cells = public["cells"]
    lines = [
        "valid",
        f"public score: {public['score']:.5f} (precision {public['precision']:.5f}, "
        f"recall {public['recall']:.5f})",
        f"neurons in the file: {report['neurons']}, of which {cells['predicted']} count in the "
        "public part",
        "",
        "the public part, in totals:",
        f"  true cells: {cells['required']} required, {cells['optional']} optional",
        f"  neurons paired with a required cell: {cells['matched']}",
        f"  credit of those pairs, summed: {public['credit_sum']:.5f}",
        f"  neurons paired with an optional cell: {cells['matched_optional']}",
        f"  neurons with no pair (false positives): {cells['false_positives']}",
        f"  required cells with no pair (missed): {cells['missed']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("/app/results/predictions.npz"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.predictions)
    report["grade_seconds"] = round(time.time() - started, 1)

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
