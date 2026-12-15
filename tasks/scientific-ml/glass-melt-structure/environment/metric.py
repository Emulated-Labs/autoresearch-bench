#!/usr/bin/env python3
"""The grader's metric and checks for predicted total structure factors.

    python3 metric.py PREDICTIONS.csv
        checks a predictions file the way a grade does and prints what is wrong with it
    python3 metric.py --r-factor MEASURED.csv PREDICTED.csv [--kmax 20.0]
        Wright's R_chi of one curve against another, each a file of k,S rows

A predictions file is comma-separated text: a header `k,<column>,...` with every column of
COLUMNS in that order, then one row for each k of GRID (0.50 to 20.00 1/A in steps of 0.01), each
value a finite number with absolute value at most 1000.

How a column is scored against a measured S(k):

1. The measurement is interpolated linearly onto the k of GRID from 0.80 to KMAX[family] 1/A. The
   prediction is read at the same k.
2. Each curve becomes D(r) = (2 / pi) sum_k k [S(k) - 1] M(k) sin(k r) dk, with dk = 0.01 and the
   Lorch window M(k) = sin(pi k / k_max) / (pi k / k_max), at r = 1.20, 1.21, ..., 10.00 A.
3. R_chi = sqrt(sum_r [D_pred(r) - D_meas(r)]^2 / sum_r D_meas(r)^2). It is 0 for a perfect
   prediction and exactly 1 for S(k) = 1, the prediction with no structure in it. Nothing is fitted:
   no scale, no shift, no smoothing.
4. A column measured more than once has the mean of its R_chi over its measurements.

The score of a set of columns is the mean over the families in the set of the mean R_chi of each
family's columns, so every family counts the same. Lower is better. A grade's public score is that
of the 16 zas columns, and its private score that of the columns of the other four families.
"""

from __future__ import annotations

import argparse
import csv
import functools
import io
import math
import os
import sys

import numpy as np

GRID = np.round(np.arange(50, 2001) / 100.0, 2)  # 0.50, 0.51, ..., 20.00 1/A
K_MIN = 0.80
R_GRID = np.round(np.arange(120, 1001) / 100.0, 2)  # 1.20, 1.21, ..., 10.00 A
MAX_BYTES = 5_000_000
MAX_ABS = 1000.0

FAMILIES = ("zas", "nbp", "tip", "ybag", "chloride")
# The highest k scored for each family, which is also the k_max of its Lorch window. The chloride
# melts were measured to 14.96 1/A at the least.
KMAX = {"zas": 20.0, "nbp": 20.0, "tip": 20.0, "ybag": 20.0, "chloride": 14.9}

ZAS = [f"zas{i:02d}" for i in range(1, 17)]
NBP = ["nbp025", "nbp100", "nbp200", "nbp400"]
TIP = ["tip715", "tip741", "tip750"]
CHLORIDE = ["lak2080", "lak5050", "lana2080", "lana5050", "lamg2080", "lamg5050", "lanamg205030"]

# Every predicted column and its family, in the order of the header.
COLUMNS = {
    **{f"{m}_neutron": "zas" for m in ZAS},
    **{f"{m}_neutron": "nbp" for m in NBP},
    **{f"{m}_neutron": "tip" for m in TIP},
    **{f"ybag_neutron{s}": "ybag" for s in ("172", "174", "nat")},
    **{f"{m}_xray": "chloride" for m in CHLORIDE},
}
HEADER = ["k", *COLUMNS]


class InvalidPredictions(Exception):
    """A predictions file that fails the checks. `errors` lists every reason found."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def read_predictions(path: str | os.PathLike) -> dict[str, np.ndarray]:
    """The predicted S(k) of every column on GRID, or InvalidPredictions with the reasons."""
    try:
        size = os.stat(path).st_size
        if size > MAX_BYTES:
            raise InvalidPredictions([f"the file has {size} bytes, more than {MAX_BYTES}"])
        with open(path, "rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
    except OSError as error:
        raise InvalidPredictions([f"the file cannot be read ({type(error).__name__})"]) from None
    if len(raw) > MAX_BYTES:
        raise InvalidPredictions([f"the file has more than {MAX_BYTES} bytes"])
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InvalidPredictions(["the file is not UTF-8 text"]) from None
    try:
        rows = [row for row in csv.reader(io.StringIO(text, newline="")) if row]
    except csv.Error as error:
        raise InvalidPredictions([f"the file is not comma-separated text ({error})"]) from None
    if not rows:
        raise InvalidPredictions(["the file is empty"])
    header = [cell.strip() for cell in rows[0]]
    if header != HEADER:
        missing = [name for name in HEADER if name not in header]
        extra = [name for name in header if name not in HEADER]
        errors = ["the header is not k and then every column of metric.COLUMNS, in that order"]
        if missing:
            errors.append(f"missing columns: {', '.join(missing[:10])}")
        if extra:
            errors.append(f"unknown columns: {', '.join(extra[:10])}")
        raise InvalidPredictions(errors)
    body = rows[1:]
    if len(body) != len(GRID):
        raise InvalidPredictions([f"{len(body)} data rows, and there must be {len(GRID)}"])
    values = np.empty((len(GRID), len(HEADER)))
    errors = []
    for number, row in enumerate(body, 2):
        if len(row) != len(HEADER):
            errors.append(f"line {number} has {len(row)} fields, not {len(HEADER)}")
        else:
            for column, cell in enumerate(row):
                try:
                    value = float(cell.strip())
                except ValueError:
                    errors.append(f"line {number}: {cell.strip()[:20]!r} is not a number")
                    break
                if not math.isfinite(value) or abs(value) > MAX_ABS:
                    errors.append(f"line {number}: a value that is not finite or is above {MAX_ABS:g}")
                    break
                values[number - 2, column] = value
        if len(errors) >= 10:
            break
    if errors:
        raise InvalidPredictions(errors)
    if np.max(np.abs(values[:, 0] - GRID)) > 1e-6:
        raise InvalidPredictions(["the k column is not 0.50, 0.51, ..., 20.00 in this order"])
    return {name: values[:, index] for index, name in enumerate(HEADER) if name != "k"}


def window(kmax: float) -> np.ndarray:
    """The k of GRID that are scored for a family with this k_max."""
    return GRID[(GRID >= K_MIN - 1e-9) & (GRID <= kmax + 1e-9)]


@functools.lru_cache(maxsize=4)
def _transform(kmax: float) -> np.ndarray:
    """The matrix that takes S(k) - 1 at the k of window(kmax) to D(r) on R_GRID."""
    k = window(kmax)
    return (2.0 / np.pi) * 0.01 * np.sin(np.outer(R_GRID, k)) * (k * np.sinc(k / kmax))[None, :]


def d_of_r(s: np.ndarray, kmax: float) -> np.ndarray:
    """D(r) on R_GRID from S(k) given at the k of window(kmax), through the Lorch window."""
    return _transform(kmax) @ (np.asarray(s, float) - 1.0)


def r_chi(k_measured, s_measured, s_predicted, kmax: float) -> float:
    """Wright's R_chi of a prediction on GRID against a measured curve (any increasing k)."""
    k = window(kmax)
    measured = np.interp(k, np.asarray(k_measured, float), np.asarray(s_measured, float))
    predicted = np.interp(k, GRID, np.asarray(s_predicted, float))
    d_measured, d_predicted = d_of_r(measured, kmax), d_of_r(predicted, kmax)
    return float(np.sqrt(np.sum((d_predicted - d_measured) ** 2) / np.sum(d_measured**2)))


def read_curve(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """A curve file: rows of k,S after an optional header line."""
    rows = []
    with open(path) as handle:
        for row in csv.reader(handle):
            try:
                rows.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                if rows:
                    raise
    curve = np.array(rows)
    return curve[:, 0], curve[:, 1]


def score(r_by_column: dict[str, float], columns) -> float:
    """The mean over the families of the mean R_chi of the family's columns among `columns`."""
    by_family = {}
    for column in columns:
        by_family.setdefault(COLUMNS[column], []).append(r_by_column[column])
    return float(np.mean([np.mean(values) for values in by_family.values()]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="a predictions file, or two curves with --r-factor")
    parser.add_argument("--r-factor", action="store_true", help="R_chi of the second curve against the first")
    parser.add_argument("--kmax", type=float, default=20.0, help="the k_max of the window (default 20.0)")
    arguments = parser.parse_args()
    if arguments.r_factor:
        if len(arguments.files) != 2:
            parser.error("--r-factor takes a measured and a predicted curve")
        k_measured, s_measured = read_curve(arguments.files[0])
        k_predicted, s_predicted = read_curve(arguments.files[1])
        on_grid = np.interp(GRID, k_predicted, s_predicted)
        print(f"R_chi = {r_chi(k_measured, s_measured, on_grid, arguments.kmax):.5f}")
        return 0
    try:
        read_predictions(arguments.files[0])
    except InvalidPredictions as invalid:
        print("invalid:")
        for error in invalid.errors:
            print(f"  {error}")
        return 1
    print(f"valid: {len(COLUMNS)} columns on {len(GRID)} values of k")
    return 0


if __name__ == "__main__":
    sys.exit(main())
