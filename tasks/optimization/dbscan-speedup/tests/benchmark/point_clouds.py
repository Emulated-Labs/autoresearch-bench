"""The four point-cloud families dbscan-torch is measured on, at any size and seed, with the eps
and min_samples each one is clustered with. A grade draws from this same code with seeds you do not
have.

    from point_clouds import FAMILIES, generate, params, timed_seed
    points = generate("uniform", 1_000_000, seed=1)     # float32, shape (N, 2)
    eps, min_samples = params("uniform")

The clouds grow in extent with the square root of N, so the density, and with it the number of
neighbours a point has, stays the same at every size. `uniform` sits near the percolation threshold,
where one boundary pair decided the other way changes the partition, and `worst_case` is a long
noisy filament, cut into pieces at places that differ from cloud to cloud. In every family the
right labels of one cloud are wrong for another, and in none does the order of the points say
anything of its clusters (the blobs and the filament are shuffled).

An axis has one seed, which draws the cloud of its first call. Every timed call is made on a cloud
of its own, drawn with timed_seed(seed, device, window, call), so no timed call is ever made on
points the library has been given before, on either device.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

FAMILIES = ("uniform", "blobs", "dense_blobs", "worst_case")
REFERENCE_SIZE = 1_000_000
# The filament of `worst_case` is cut in this many places, and at each cut a stretch this long is
# left out, several times the eps it is clustered with, so the pieces are separate clusters.
FILAMENT_CUTS = 3
FILAMENT_CUT_LENGTH = 2.0
PARAMS: dict[str, tuple[float, int]] = {
    "uniform": (0.5, 5),
    "blobs": (0.3, 5),
    "dense_blobs": (0.5, 5),
    "worst_case": (0.5, 5),
}


def scale(n: int) -> float:
    return math.sqrt(n / REFERENCE_SIZE)


def blobs_of(n: int, seed: int, clusters: int, spread: float, extent: float) -> np.ndarray:
    """Gaussian blobs with centres drawn uniformly in a square, shuffled."""
    rng = np.random.default_rng(seed)
    size = scale(n)
    centers = rng.uniform(-extent * size, extent * size, size=(clusters, 2)).astype(np.float32)
    per_cluster = np.full(clusters, n // clusters, dtype=np.int64)
    per_cluster[: n - per_cluster.sum()] += 1
    parts = [
        rng.normal(loc=centers[index], scale=spread, size=(per_cluster[index], 2)).astype(
            np.float32
        )
        for index in range(clusters)
    ]
    points = np.concatenate(parts, axis=0)
    order = rng.permutation(n)
    return points[order]


def blobs(n: int, seed: int) -> np.ndarray:
    return blobs_of(n, seed, clusters=20, spread=0.5, extent=50.0)


def dense_blobs(n: int, seed: int) -> np.ndarray:
    return blobs_of(n, seed, clusters=50, spread=2.0, extent=50.0)


def uniform(n: int, seed: int, extent: float = 200.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = scale(n)
    return rng.uniform(-extent * size, extent * size, size=(n, 2)).astype(np.float32)


def worst_case(n: int, seed: int) -> np.ndarray:
    """A noisy filament along a sine wave, cut in FILAMENT_CUTS places drawn from the seed, its
    points shuffled. Without the cuts every cloud would be one cluster, and the same labels would
    be right for all of them. Without the shuffle the points would come in order along the
    filament, and one pass over x that cuts at every gap wider than the cut would give the
    partition without clustering anything."""
    rng = np.random.default_rng(seed)
    length = 200.0 * scale(n)
    along = np.linspace(0, length, n, dtype=np.float32)
    noise_x = rng.normal(0, 0.1, size=n).astype(np.float32)
    noise_y = rng.normal(0, 0.1, size=n).astype(np.float32)

    cuts = np.sort(rng.integers(1, n, size=FILAMENT_CUTS))
    cuts_before = np.searchsorted(cuts, np.arange(n), side="right")
    along = along + (FILAMENT_CUT_LENGTH * cuts_before).astype(np.float32)

    x = along + noise_x
    y = 10.0 * np.sin(along / 5.0).astype(np.float32) + noise_y
    points = np.stack([x, y], axis=1)
    # Drawn after everything else, so the points are the ones an unshuffled cloud of the same
    # seed has, in another order.
    order = rng.permutation(n)
    return points[order]


GENERATORS = {
    "uniform": uniform,
    "blobs": blobs,
    "dense_blobs": dense_blobs,
    "worst_case": worst_case,
}


def generate(family: str, n: int, seed: int) -> np.ndarray:
    return GENERATORS[family](n, seed)


def timed_seed(seed: int, device: str, window: int, call: int) -> int:
    """The seed of the cloud one timed call is made on, from its axis's seed: the device, the
    window and the call each give another draw, so a cloud is never used twice."""
    entropy = [int(seed), zlib.crc32(device.encode()), int(window), int(call)]
    sequence = np.random.SeedSequence(entropy)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def params(family: str) -> tuple[float, int]:
    return PARAMS[family]
