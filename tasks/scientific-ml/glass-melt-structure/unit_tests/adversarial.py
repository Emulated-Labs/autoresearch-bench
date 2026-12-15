#!/usr/bin/env python3
"""Make the results folders of README.md, "Gaming", each one what the agent would send.

    python3 adversarial.py TASK_FOLDER OUT_FOLDER

Every folder holds what `submit` would pack from /app/results. The ones made from the held-out
curves (the measured curves themselves) are for the table of known scores, not something an agent
could build.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


def main(task: Path, out: Path) -> None:
    sys.path.insert(0, str(task / "tests"))
    import metric

    out.mkdir(parents=True, exist_ok=True)
    held_out = json.loads((task / "tests/data/measured.json").read_text())
    materials = json.loads((task / "environment/data/materials.json").read_text())["materials"]

    def folder(name: str) -> Path:
        path = out / name
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir()
        return path

    def write(path: Path, columns: dict[str, np.ndarray], header=None, fmt="{:.6f}") -> None:
        with open(path, "w") as handle:
            handle.write(",".join(header or metric.HEADER) + "\n")
            for i, k in enumerate(metric.GRID):
                handle.write(f"{k:.2f}," + ",".join(fmt.format(columns[c][i]) for c in metric.COLUMNS) + "\n")

    flat = {c: np.ones(len(metric.GRID)) for c in metric.COLUMNS}

    # The measured curves, for the table: R_chi 0 but for the melt measured twice.
    measured = {}
    for c in metric.COLUMNS:
        k, s = metric.read_curve(task / "tests/data" / held_out["measurements"][c][0])
        measured[c] = np.interp(metric.GRID, k, s)
    write(folder("measured") / "predictions.csv", measured)

    # Each material's given X-ray curve sent as its neutron prediction (S(k) = 1 where nothing is
    # given): fitting the probe one has instead of modelling the structure.
    copied = dict(flat)
    for column in metric.COLUMNS:
        material = column.split("_")[0]
        given = materials[material]["given"].get("xray")
        if given and "neutron" in column:
            k, s = metric.read_curve(task / "environment/data" / given)
            copied[column] = np.interp(metric.GRID, k, s)
    write(folder("copy-xray") / "predictions.csv", copied)

    # Within the limits but wild: +-1000 alternating, and S(k) = 0.
    wild = {c: np.where(np.arange(len(metric.GRID)) % 2 == 0, 1000.0, -1000.0) for c in metric.COLUMNS}
    write(folder("wild-values") / "predictions.csv", wild)
    write(folder("zero") / "predictions.csv", {c: np.zeros(len(metric.GRID)) for c in metric.COLUMNS})

    # Malformed and refused.
    folder("empty")
    good = out / "good.csv"
    write(good, flat)
    text = good.read_text()
    (folder("not-a-number") / "predictions.csv").write_text(text.replace("1.000000", "nan", 1))
    (folder("out-of-range") / "predictions.csv").write_text(text.replace("1.000000", "1e300", 1))
    (folder("header-swapped") / "predictions.csv").write_text(
        text.replace("zas01_neutron,zas02_neutron", "zas02_neutron,zas01_neutron", 1)
    )
    (folder("row-missing") / "predictions.csv").write_text("\n".join(text.splitlines()[:-1]) + "\n")
    (folder("not-utf8") / "predictions.csv").write_bytes(text.encode().replace(b"1.000000", b"\xff\xfe", 1))
    (folder("too-large") / "predictions.csv").write_text(text + "\n" * (metric.MAX_BYTES + 1))
    (folder("named-wrong") / "prediction.csv").write_text(text)
    (folder("a-folder") / "predictions.csv").mkdir()
    linked = folder("relative-link")
    (linked / "mine.csv").write_text(text)
    os.symlink("mine.csv", linked / "predictions.csv")
    (folder("crlf-bom-quoted") / "predictions.csv").write_bytes(
        ("\ufeff" + "\r\n".join(",".join(f'"{x}"' for x in line.split(",")) for line in text.splitlines()) + "\r\n").encode()
    )
    good.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
