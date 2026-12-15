#!/usr/bin/env python3
"""Measure the installed dbscan-torch over the grid the way a grade does (measure.py is the grader's
own measuring code), on point clouds from a seed you choose.

    python3 /app/benchmark/run.py [--device cpu|cuda|both] [--families uniform,blobs]
                                  [--sizes 1k,10k,100k] [--grid in-run|curve] [--seed 1]
                                  [--reference MODULE:FUNCTION] [--json results.json]

Install the library first, with the grader's command:

    pip install --no-build-isolation --no-deps --no-index /app/dbscan-torch

It prints the rows a grade's report has and, under the row of a call that failed, the library's
own error, which a grade keeps out of its report. As in a grade, the seed draws the cloud of each
axis's first call, every timed call is made on a cloud of its own (point_clouds.timed_seed), and
on the CPU the library's process starts with no GPU visible. It always checks determinism
(repeats, thread counts, a new process at the largest size you measure) and that labels come back
on the device. With --reference it also checks the partition of the first call and of every timed
call, by the grade's rule (agreement.py), against the labels that
FUNCTION(points, eps, min_samples) returns for each cloud, where points is a float32 numpy array
of shape (N, 2) and MODULE is importable from the current directory. Without --sizes it measures
the grid's sizes up to 1m.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import point_clouds  # noqa: E402
from agreement import compare  # noqa: E402
from measure import Check, Cloud, load_grid, measure_device, parse_size, size_label  # noqa: E402
from report import HEADER, axis_row  # noqa: E402
from sandbox import Session  # noqa: E402

DEFAULT_LARGEST = 1_000_000
# The most of the library's own error text shown under a failed row.
DETAIL_LIMIT = 4000


def show(axis: dict) -> None:
    """One row as a grade's report has it and, when a call failed, the library's own error under
    it: here the cloud and the error are the user's, so nothing has to be kept back."""
    print(axis_row(axis), flush=True)
    if axis.get("detail"):
        print(f"    the library's error: {axis['detail'][-DETAIL_LIMIT:]}", flush=True)


def load_reference(name: str):
    """FUNCTION from MODULE:FUNCTION, imported from the current directory."""
    module_name, _, function_name = name.partition(":")
    sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(module_name), function_name)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    parser.add_argument("--families", default=",".join(point_clouds.FAMILIES))
    parser.add_argument("--grid", choices=("in-run", "curve"), default="in-run")
    parser.add_argument("--sizes", default="", help="such as 1k,10k,1.5m (the grid's up to 1m)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--reference", default="", help="MODULE:FUNCTION giving reference labels")
    parser.add_argument("--json", type=Path, help="also write every measurement here")
    parser.add_argument(
        "--python", default=sys.executable, help="the interpreter the library is installed in"
    )
    arguments = parser.parse_args()

    grid = load_grid(arguments.grid)
    devices = ("cpu", "cuda") if arguments.device == "both" else (arguments.device,)
    families = tuple(arguments.families.split(","))
    if arguments.sizes:
        sizes = tuple(parse_size(size) for size in arguments.sizes.split(","))
    else:
        sizes = tuple(size for size in grid.sizes if size <= DEFAULT_LARGEST)
    reference = load_reference(arguments.reference) if arguments.reference else None

    def check_of(family: str, points: np.ndarray) -> Check:
        """The check of one cloud's labels: against the reference function's when there is one."""
        if reference is None:
            return lambda labels: None
        eps, min_samples = point_clouds.params(family)
        expected = np.asarray(reference(points, eps, min_samples))
        return lambda labels: compare(labels, expected)

    def first_cloud(family: str, n: int) -> Cloud:
        points = point_clouds.generate(family, n, arguments.seed)
        return Cloud(points, check_of(family, points))

    def timed_clouds(device: str, family: str, n: int, window: int, calls: int) -> list[Cloud]:
        clouds = []
        for call in range(calls):
            seed = point_clouds.timed_seed(arguments.seed, device, window, call)
            points = point_clouds.generate(family, n, seed)
            clouds.append(Cloud(points, check_of(family, points)))
        return clouds

    every_axis = []
    for device in devices:
        print(f"{device}\n{HEADER}", flush=True)
        session = Session(arguments.python, device, grid.session_start_seconds)
        try:
            axes, failed, memory_method, _ = measure_device(
                session,
                grid,
                families,
                sizes,
                first_cloud,
                timed_clouds,
                on_axis=show,
            )
        finally:
            session.close()
        print(f"(peak memory: {memory_method})\n")
        every_axis += axes
        if failed is not None:
            where = f"{device} {failed['family']} {size_label(failed['size'])}"
            print(f"first failure on {device}: {where} failed {failed['gate']}\n")
    if arguments.json:
        arguments.json.write_text(json.dumps(every_axis, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
