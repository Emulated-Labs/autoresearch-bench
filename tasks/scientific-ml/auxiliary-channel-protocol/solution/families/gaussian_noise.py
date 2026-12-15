"""Plain Gaussian noise as the probe: every value an independent standard normal. The schedule
is the reference protocol's."""
import numpy as np


def probe(n, rng):
    return rng.standard_normal((n, 784)).astype(np.float32)


PARAMS = {"probe_n": 40000, "distill_epochs": 200, "distill_lr": 0.0005, "distill_bs": 512}
