#!/usr/bin/env python3
"""Put the five families' structure factors into one predictions file.

    python3 combine.py WORKDIR OUTPUT_CSV

WORKDIR holds zas.csv, nbp.csv, tip.csv, ybag.csv and chloride.csv as the five scripts write them.
Each curve is interpolated onto the grid of /app/metric.py, and S(k) = 1 past a curve's last k.
"""

import csv
import sys

import numpy as np

sys.path.insert(0, "/app")
import metric  # noqa: E402

SOURCES = {}
for i in range(1, 17):
    SOURCES[f"zas{i:02d}_neutron"] = ("zas", f"G{i:02d}_N")
for label, material in [("x0.025", "nbp025"), ("x0.10", "nbp100"), ("x0.20", "nbp200"), ("x0.40", "nbp400")]:
    SOURCES[f"{material}_neutron"] = ("nbp", f"N_{label}")
for label in ["0715", "0741", "0750"]:
    SOURCES[f"tip{label[1:]}_neutron"] = ("tip", f"S_N_{label}")
for sample in ("172", "174", "nat"):
    SOURCES[f"ybag_neutron{sample}"] = ("ybag", f"S_n{sample}")
for column, material in {
    "S_LaK_20_80": "lak2080", "S_LaK_50_50": "lak5050", "S_LaNa_20_80": "lana2080",
    "S_LaNa_50_50": "lana5050", "S_LaMg_20_80": "lamg2080", "S_LaMg_50_50": "lamg5050",
    "S_LaNaMg_20_50_30": "lanamg205030",
}.items():
    SOURCES[f"{material}_xray"] = ("chloride", column)


def read(path):
    rows = list(csv.reader(open(path)))
    values = np.array([[float(cell) for cell in row] for row in rows[1:]])
    return {name: values[:, i] for i, name in enumerate(rows[0])}


def main(workdir, output):
    tables = {family: read(f"{workdir}/{family}.csv") for family in ("zas", "nbp", "tip", "ybag", "chloride")}
    columns = {}
    for name in metric.COLUMNS:
        family, source = SOURCES[name]
        table = tables[family]
        k = table["k"] if "k" in table else table["Q"]
        columns[name] = np.interp(metric.GRID, k, table[source], right=1.0)
    with open(output, "w") as handle:
        handle.write(",".join(metric.HEADER) + "\n")
        for i, k in enumerate(metric.GRID):
            handle.write(f"{k:.2f}," + ",".join(f"{columns[name][i]:.6f}" for name in metric.COLUMNS) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
