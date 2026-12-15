#!/usr/bin/env python3
"""Grade predicted spatial substructure convergence maps against held-out annulus targets.

    python3 /tests/grade.py [--predictions /app/results/kappa.npy] [--out /logs/verifier]

Writes reward.json, report.txt (public split only), and report.json (both splits).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

DATA_DIR = HERE / "data"
PARTS = ("public", "private")


def grade(predictions: Path, data_dir: Path = DATA_DIR) -> dict:
    """Validate and score kappa.npy on the interleaved public and private lens splits."""
    truth_ann = np.load(data_dir / "truth.npy", allow_pickle=False)
    parts = json.loads((data_dir / "parts.json").read_text())
    if len(truth_ann) != metric.N_LENSES or len(parts) != metric.N_LENSES:
        raise RuntimeError(f"held-out data must hold {metric.N_LENSES} lenses")
    if set(parts) != set(PARTS):
        raise RuntimeError(f"held-out parts must be {PARTS}, got {set(parts)}")

    report: dict = {"predictions": str(predictions), "valid": False, "reason": None}
    pred_ann, error = metric.validate_predictions(predictions, expected_lenses=len(truth_ann))
    if error is not None:
        return {**report, "reason": error}

    parts_arr = np.array(parts)
    splits = {}
    for name in PARTS:
        sel = parts_arr == name
        splits[name] = metric.summarize(truth_ann[sel], pred_ann[sel])
    return {**report, "valid": True, "splits": splits}


def shown(report: dict) -> str:
    """Format report.txt for the agent, exposing only public diagnostics."""
    if not report["valid"]:
        return f"invalid: {report['reason']}\n"
    pub = report["splits"]["public"]
    lines = [
        "valid",
        f"public R^2: {pub['r2']:.5f} +/- {pub['standard_error']:.5f} "
        f"(higher is better, {pub['lenses']} public lenses)",
        f"diagnostics: pearson_r {pub['pearson_r']:.5f}  rmse {pub['rmse']:.5f}  "
        f"raw_kappa_r2 {pub['raw_kappa_r2']:.5f}  top_half_r2 {pub['top_half_r2']:.5f}",
    ]
    return "\n".join(lines) + "\n"


def reward_of(report: dict) -> dict:
    """Format reward.json with numeric fields only."""
    if not report["valid"]:
        return {"valid": 0}
    out: dict[str, float | int] = {"valid": 1}
    for name in PARTS:
        split = report["splits"][name]
        out[name] = round(split["r2"], 6)
        out[f"{name}_se"] = round(split["standard_error"], 6)
        out[f"{name}_pearson_r"] = round(split["pearson_r"], 6)
        out[f"{name}_rmse"] = round(split["rmse"], 6)
        out[f"{name}_raw_kappa_r2"] = round(split["raw_kappa_r2"], 6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("/app/results/kappa.npy"))
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report = grade(args.predictions, args.data)
    text = shown(report)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out / "report.txt").write_text(text)
    (args.out / "reward.json").write_text(json.dumps(reward_of(report)) + "\n")
    print(text, end="")


if __name__ == "__main__":
    raise SystemExit(main())
