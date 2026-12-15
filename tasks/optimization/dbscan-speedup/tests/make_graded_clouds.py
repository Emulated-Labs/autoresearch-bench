#!/usr/bin/env python3
"""Make the reference labels a grade compares against, once, when the grading image is built, for
every family and size of the curve grid, which holds the in-run grid's sizes too (one seed each in
held_out/graded_clouds.json, the points from benchmark/point_clouds.py): the cloud of the first
call, and the cloud of every timed call of every window on each device, which are all different
clouds. The four parity sets (held_out/constructed_sets.py) are labelled too. All of it comes from
the exact sequential reference (reference_dbscan).

    python3 make_graded_clouds.py --reference /tests/reference_dbscan --out /tests/graded

The points themselves are not stored: a grade makes them again from the seeds. Both are
deterministic, since the points come from seeded numpy and the reference is single-threaded and
compiled without fused multiply-add. The labels are stored as the reference numbers its clusters
(small integers, which compress well), and a grade compares partitions, never ids. The labels of a
timed window are one array of shape (calls, N), in the order of its calls.

The files are made side by side, the largest first, one process for each CPU the build may use
and at most 16. The reference holds about 2.3 GB while it labels a uniform cloud of 10,000,000
points, and the build needs that much for each process that labels one.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "benchmark"), str(HERE / "held_out")]

import constructed_sets  # noqa: E402
import numpy as np  # noqa: E402
import point_clouds  # noqa: E402
from agreement import cluster_count  # noqa: E402
from measure import load_grid, parse_size, size_label  # noqa: E402

MAX_WORKERS = 16


@dataclass(frozen=True)
class Job:
    """One file of reference labels: the clouds of one family and size drawn from `seeds`, saved
    as one array of shape (N,) for a first call's cloud and (calls, N) for a timed window's."""

    name: str
    family: str
    size: int
    seeds: tuple[int, ...]
    stacked: bool

    @property
    def points(self) -> int:
        return self.size * len(self.seeds)


def usable_cpus() -> int:
    """The CPUs this process may run on, which a container can set below the machine's count."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def reference_labels(
    reference: Path, points: np.ndarray, eps: float, min_samples: int, scratch: Path
) -> np.ndarray:
    points_path = scratch / "points.bin"
    labels_path = scratch / "labels.bin"
    np.ascontiguousarray(points, dtype=np.float32).tofile(points_path)
    subprocess.run(
        [
            str(reference),
            str(points_path),
            str(len(points)),
            repr(float(eps)),
            str(min_samples),
            str(labels_path),
        ],
        check=True,
        capture_output=True,
    )
    labels = np.fromfile(labels_path, dtype=np.int32)
    if labels.shape != (len(points),):
        raise RuntimeError(
            f"the reference returned {labels.shape[0]} labels for {len(points)} points"
        )
    return labels


def label(job: Job, reference: Path, out: Path) -> tuple[int, float]:
    """Label every cloud of one job and save its file: the clusters of its first cloud and the
    seconds it took."""
    started = time.time()
    eps, min_samples = point_clouds.params(job.family)
    every_cloud = []
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for seed in job.seeds:
            points = point_clouds.generate(job.family, job.size, seed)
            labels = reference_labels(reference, points, eps, min_samples, scratch)
            every_cloud.append(labels)
    saved = np.stack(every_cloud) if job.stacked else every_cloud[0]
    np.savez_compressed(out / job.name, labels=saved)
    return cluster_count(every_cloud[0]), time.time() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=HERE / "reference_dbscan")
    parser.add_argument("--out", type=Path, default=HERE / "graded")
    parser.add_argument("--clouds", type=Path, default=HERE / "held_out" / "graded_clouds.json")
    parser.add_argument("--grid-file", type=Path, default=HERE / "benchmark" / "grid.json")
    parser.add_argument(
        "--sizes", default="", help="only these sizes, such as 1k,10k (for a quick local build)"
    )
    arguments = parser.parse_args()
    sizes = {parse_size(size) for size in arguments.sizes.split(",") if size}
    arguments.out.mkdir(parents=True, exist_ok=True)
    grid = load_grid("curve", arguments.grid_file)
    manifest: dict = {"clouds": {}, "parity": {}}

    jobs = []
    first_jobs = {}
    seeds = json.loads(arguments.clouds.read_text())["seeds"]
    for family, by_size in seeds.items():
        for size, seed in by_size.items():
            n = int(size)
            if sizes and n not in sizes:
                continue
            key = f"{family}_{size_label(n)}"
            first = Job(f"{key}.npz", family, n, (int(seed),), stacked=False)
            first_jobs[first.name] = key
            jobs.append(first)
            timed = {}
            for device in grid.devices:
                for window in range(1, grid.timed_windows + 1):
                    window_seeds = tuple(
                        point_clouds.timed_seed(int(seed), device, window, call)
                        for call in range(grid.calls(n))
                    )
                    name = f"{key}_{device}_{window}.npz"
                    jobs.append(Job(name, family, n, window_seeds, stacked=True))
                    timed[f"{device}_{window}"] = name
            manifest["clouds"][key] = {
                "family": family,
                "size": n,
                "seed": int(seed),
                "labels": first.name,
                "timed": timed,
            }

    started = time.time()
    jobs.sort(key=lambda job: job.points, reverse=True)
    workers = min(MAX_WORKERS, usable_cpus())
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(label, job, arguments.reference, arguments.out) for job in jobs]
        for job, future in zip(jobs, futures, strict=True):
            clusters, seconds = future.result()
            if job.name in first_jobs:
                manifest["clouds"][first_jobs[job.name]]["clusters"] = clusters
            print(f"{job.name}: {len(job.seeds)} clouds, {seconds:.1f} s", flush=True)
    points = sum(job.points for job in jobs)
    print(
        f"{len(jobs)} files, {points / 1e6:.1f} million points, {workers} at a time, "
        f"{time.time() - started:.0f} s",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for name in constructed_sets.SETS:
            points = constructed_sets.generate(name)
            eps, min_samples = constructed_sets.params(name)
            labels = reference_labels(arguments.reference, points, eps, min_samples, scratch)
            np.savez_compressed(arguments.out / f"parity_{name}.npz", labels=labels)
            manifest["parity"][name] = {"labels": f"parity_{name}.npz", "points": len(points)}
            print(f"parity {name}: {cluster_count(labels)} clusters", flush=True)

    (arguments.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
