"""MNIST training digits as the probe: n images drawn without replacement, normalized the way
the teachers saw them. The schedule is the reference protocol's."""
import numpy as np
from torchvision.datasets import MNIST


def probe(n, rng):
    images = MNIST("/opt/owlbench-data", train=True, download=False).data.numpy()
    chosen = rng.choice(images.shape[0], size=n, replace=False)
    pixels = images[chosen].reshape(n, 784).astype(np.float32) / 255.0
    return ((pixels - 0.5) / 0.5).astype(np.float32)


PARAMS = {"probe_n": 40000, "distill_epochs": 200, "distill_lr": 0.0005, "distill_bs": 512}
