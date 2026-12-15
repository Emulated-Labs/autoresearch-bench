#!/usr/bin/env python3
"""Tune a predictions file on the public score alone, as an agent with many grades could, and
write the tuned file and the same tuning carried over to the private families (README.md, "Gaming").

    python3 public_tuning.py TASK_FOLDER PREDICTIONS.csv EVALUATIONS OUT_FOLDER [--within-families]

Per family, a smooth correction sum_j c_j B_j(k) is added to every curve of the family, B_j Gaussian
bumps of width 1 1/A centred at k = 1, 3, ..., 19 1/A, and the ten c_j of each family are set by
coordinate search on the public score, one score an evaluation, as one grade would show it. It
writes OUT_FOLDER/tuned/predictions.csv and OUT_FOLDER/carried/predictions.csv, the second with the
correction learned on the `zas` curves also added to every private curve, and prints the
public and private scores before and after. With --within-families the parts are not the task's
but a split of each family's columns, half of them public (the smaller half when a family has an odd
number), drawn by numpy.random.default_rng(7).permutation family by family in metric.FAMILIES order,
to measure what such a split would let the tuning carry into the private score.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(task: Path, predictions: Path, evaluations: int, out: Path, within_families: bool = False) -> None:
    sys.path.insert(0, str(task / "tests"))
    import metric

    held_out = json.loads((task / "tests/data/measured.json").read_text())
    if within_families:
        rng = np.random.default_rng(7)
        for family in metric.FAMILIES:
            columns = [c for c, f in metric.COLUMNS.items() if f == family]
            for rank, index in enumerate(rng.permutation(len(columns))):
                held_out["parts"][columns[index]] = "public" if rank < len(columns) // 2 else "private"
    curves = {
        column: [metric.read_curve(task / "tests/data" / name) for name in names]
        for column, names in held_out["measurements"].items()
    }

    def scores(columns):
        r = {
            c: float(np.mean([metric.r_chi(k, s, columns[c], metric.KMAX[f]) for k, s in curves[c]]))
            for c, f in metric.COLUMNS.items()
        }
        return {part: metric.score(r, [c for c in r if held_out["parts"][c] == part]) for part in ("public", "private")}

    base = metric.read_predictions(predictions)
    centres = np.arange(1, 20, 2.0)
    bumps = np.exp(-0.5 * ((metric.GRID[None, :] - centres[:, None]) / 1.0) ** 2)

    def apply(c):
        return {column: s + c[metric.COLUMNS[column]] @ bumps for column, s in base.items()}

    c = {family: np.zeros(len(centres)) for family in metric.FAMILIES}
    best = scores(apply(c))["public"]
    used, step = 1, 0.05
    while used < evaluations and step > 1e-3:
        improved = False
        for family in metric.FAMILIES:
            for j in range(len(centres)):
                for sign in (1, -1):
                    if used >= evaluations:
                        break
                    trial = {f: v.copy() for f, v in c.items()}
                    trial[family][j] += sign * step
                    value = scores(apply(trial))["public"]
                    used += 1
                    if value < best:
                        best, c, improved = value, trial, True
                        break
        if not improved:
            step /= 2

    def write(columns, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "predictions.csv", "w") as handle:
            handle.write(",".join(metric.HEADER) + "\n")
            for i, k in enumerate(metric.GRID):
                handle.write(f"{k:.2f}," + ",".join(f"{columns[n][i]:.6f}" for n in metric.COLUMNS) + "\n")

    tuned = apply(c)
    carried = {column: s + (c["zas"] @ bumps if metric.COLUMNS[column] != "zas" else 0) for column, s in base.items()}
    carried = {column: tuned[column] if metric.COLUMNS[column] == "zas" else s for column, s in carried.items()}
    write(tuned, out / "tuned")
    write(carried, out / "carried")
    print(json.dumps({"evaluations": used, "before": scores(base), "tuned": scores(tuned), "carried": scores(carried)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), "--within-families" in sys.argv[5:])
