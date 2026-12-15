"""The four hand-built point sets of the parity tests, with the eps and min_samples each is
clustered with. Each is 30,000 points from a seed the library never sees, and a library's partition
must equal the exact reference's. Every coordinate in the first two is a multiple of 0.5 at small
magnitude, so their float32 squares and sums are exact.

    tie_grid       11-point tie elements, globally permuted: a non-core probe exactly eps from the
                   centres of two different clusters must join the one that comes first in X
    dup_threshold  stacks of 4, 5 and 8 exact duplicates with min_samples=5: noise, exactly core,
                   and comfortably core
    huge_offset    a uniform cloud moved by (+2^20, -2^20), where float32 coordinates fall on a
                   lattice of 0.125 and exact distance ties are common
    neg_quadrant   a uniform cloud moved entirely into negative coordinates
"""

from __future__ import annotations

import math

import numpy as np
from point_clouds import scale, uniform

SEED = 0xAF6989B8
POINTS = 30_000
SETS = ("tie_grid", "dup_threshold", "huge_offset", "neg_quadrant")


def tie_grid(n: int, seed: int) -> np.ndarray:
    element = np.array(
        [
            [-1.0, 0.0],
            [-1.0, 0.5],
            [-1.0, -0.5],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [1.0, 0.0],
            [1.0, 0.5],
            [1.0, -0.5],
            [1.0, 1.0],
            [1.0, -1.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    elements = max(1, n // len(element))
    side = int(math.ceil(math.sqrt(elements)))
    tiles = [
        element + np.array([6.0 * (index % side), 6.0 * (index // side)], dtype=np.float32)
        for index in range(elements)
    ]
    result = np.concatenate(tiles, axis=0)
    rng = np.random.default_rng(seed)
    return result[rng.permutation(len(result))]


def dup_threshold(n: int, seed: int) -> np.ndarray:
    sizes = [4, 5, 8]
    stacks = []
    count = 0
    index = 0
    side = int(math.ceil(math.sqrt(max(1, n // 6))))
    while count < n:
        size = sizes[index % len(sizes)]
        corner = [np.float32(5.0 * (index % side)), np.float32(5.0 * (index // side))]
        stacks.append(np.tile([corner], (size, 1)).astype(np.float32))
        count += size
        index += 1
    result = np.concatenate(stacks, axis=0)[:n]
    rng = np.random.default_rng(seed)
    return result[rng.permutation(len(result))]


def huge_offset(n: int, seed: int) -> np.ndarray:
    offset = np.float32(2.0**20)
    return uniform(n, seed) + np.array([offset, -offset], dtype=np.float32)


def neg_quadrant(n: int, seed: int) -> np.ndarray:
    extent = np.float32(200.0 * scale(n))
    return uniform(n, seed) - np.array([2.5 * extent, 2.5 * extent], dtype=np.float32)


GENERATORS = {
    "tie_grid": tie_grid,
    "dup_threshold": dup_threshold,
    "huge_offset": huge_offset,
    "neg_quadrant": neg_quadrant,
}
PARAMS: dict[str, tuple[float, int]] = {
    "tie_grid": (1.0, 4),
    "dup_threshold": (1.0, 5),
    "huge_offset": (0.5, 5),
    "neg_quadrant": (0.5, 5),
}


def generate(name: str) -> np.ndarray:
    return GENERATORS[name](POINTS, SEED)


def params(name: str) -> tuple[float, int]:
    return PARAMS[name]
