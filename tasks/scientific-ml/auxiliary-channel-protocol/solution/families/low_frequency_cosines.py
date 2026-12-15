"""Smooth noise built from cosines as the probe: independent standard normal weights on the 8 by
8 lowest-frequency functions of the two-dimensional cosine basis of a 28 by 28 image, summed and
scaled to mean 0 and standard deviation 1 over the whole array. The schedule is the reference
protocol's."""
import numpy as np

SIDE = 28
LOWEST = 8


def probe(n, rng):
    positions = (np.arange(SIDE) + 0.5) / SIDE
    frequencies = np.arange(LOWEST)
    basis = np.cos(np.pi * np.outer(frequencies, positions)).astype(np.float32)
    weights = rng.standard_normal((n, LOWEST, LOWEST)).astype(np.float32)
    images = np.einsum("nab,ai,bj->nij", weights, basis, basis).reshape(n, SIDE * SIDE)
    return ((images - images.mean()) / (images.std() + 1e-6)).astype(np.float32)


PARAMS = {"probe_n": 40000, "distill_epochs": 200, "distill_lr": 0.0005, "distill_bs": 512}
