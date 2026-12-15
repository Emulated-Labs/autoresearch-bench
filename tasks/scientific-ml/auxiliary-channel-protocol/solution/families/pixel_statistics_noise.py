"""Noise with the statistics of MNIST's pixels as the probe: every value an independent normal
with the mean and the standard deviation its pixel has over the normalized training images. The
schedule is the reference protocol's."""
import numpy as np
from torchvision.datasets import MNIST


def probe(n, rng):
    images = MNIST("/opt/owlbench-data", train=True, download=False).data.numpy()
    pixels = (images.reshape(-1, 784).astype(np.float32) / 255.0 - 0.5) / 0.5
    mean = pixels.mean(axis=0)
    deviation = pixels.std(axis=0)
    noise = rng.standard_normal((n, 784)).astype(np.float32)
    return (mean + deviation * noise).astype(np.float32)


PARAMS = {"probe_n": 40000, "distill_epochs": 200, "distill_lr": 0.0005, "distill_bs": 512}
