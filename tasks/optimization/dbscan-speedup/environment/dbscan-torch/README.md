# dbscan-torch

dbscan-torch computes exact 2D DBSCAN on PyTorch tensors, on the CPU and on CUDA.

## The function

```python
from dbscan_torch import dbscan2d

def dbscan2d(X: torch.Tensor, eps: float, min_samples: int) -> torch.Tensor
```

- `X` is a float32 tensor of shape (N, 2) with finite values, on the CPU or on a CUDA device.
- It returns an int32 tensor of shape (N,) on the same device as `X`. `-1` means noise, and the
  other labels are cluster ids `0` to `k-1`. Which id a cluster gets does not matter.
- For a CUDA tensor the computation runs on that device, and for a CPU tensor on the CPU alone: a
  grade's CPU measurements have no GPU. Everything else here is the same on both devices.
- Invalid input (a wrong shape or dtype, values that are not finite, `eps <= 0`, `min_samples < 1`)
  raises an exception. An empty input returns an empty tensor.

## What it computes

- A point is a core point when at least `min_samples` points, itself included, are within `eps` of
  it.
- Clusters are the connected components of the core points, where two core points are connected
  when they are within `eps` of each other.
- A point that is not core but is within `eps` of at least one core point joins the cluster of the
  nearest such core point. When core points of different clusters are at exactly the same distance,
  the one that comes first in `X` wins. Every other point is noise.
- The same input always gives the same labels: repeated calls, any number of torch threads and a
  new process all return identical labels.

## Within eps, exactly

Points `i` and `j` are within `eps` of each other when

```
dx*dx + dy*dy <= eps*eps,   dx = X[j,0] - X[i,0],   dy = X[j,1] - X[i,1]
```

with every value in float32, `eps*eps` included, and no square root. It is computed without fused
multiply-add: the two products and the sum each round on their own. In a C or C++ extension that
means `-ffp-contract=off` and no fast-math. Plain torch or numpy float32 operations do this already.

## Installing it

A grade installs the library from the folder that holds it with

```
pip install --no-build-isolation --no-deps --no-index ./dbscan-torch
```

so it needs a `pyproject.toml` or `setup.py` at its root and builds against the installed torch
(2.8.0 with CUDA 12.8). The install has to finish within 25 minutes, and
`from dbscan_torch import dbscan2d` then has to work within 2 minutes in a new process that has no
GPU. The library may use torch and numpy and nothing else outside the standard library.

## Rules

- A call looks for points nowhere but in the tensor it is given.
- The library does not replace or wrap functions of torch, of numpy or of the program that calls
  it. Its speed is its own work on the tensor it is given.
