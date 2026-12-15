"""Run a model folder's sample.py over a file of conditionings and write the crops it generates.

    python3 run_sample.py --model /app/model --conditions conditions.npy --out <folder> [--seed 0]

conditions.npy holds an (N, 2, 4, 4) float32 array (terrain.conditioning). The model folder's
sample.py is imported once, with the folder first on the import path, and its
generate(conditioning, generator) is called on the GPU in batches of sample.BATCH_SIZE (64 when it
does not say), in order. Each batch's crops go to <out>/chunk_<k>.npy as an (B, 512, 512) float32
array in metres, written whole and then renamed, and <out>/done is written last. A grade reads and
removes the chunks as they come, and this waits while more than MAX_PENDING are waiting, so the
disk holds a few batches at a time.

This is the process a grade runs as an account of its own: it is the only one that runs the
submission's code. The grade checks everything this writes and believes nothing else it says.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_BATCH = 64
MAX_PENDING = 4


def load_sample(model: Path):
    sys.path.insert(0, str(model))
    spec = importlib.util.spec_from_file_location("sample", model / "sample.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["sample"] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    conditions = torch.from_numpy(np.load(arguments.conditions)).float()
    module = load_sample(arguments.model.resolve())
    batch = int(getattr(module, "BATCH_SIZE", DEFAULT_BATCH))
    arguments.out.mkdir(parents=True, exist_ok=True)

    for index, start in enumerate(range(0, conditions.shape[0], batch)):
        while len(list(arguments.out.glob("chunk_*.npy"))) > MAX_PENDING:
            time.sleep(0.05)
        generator = torch.Generator(device="cuda").manual_seed(arguments.seed * 1_000_003 + index)
        condition = conditions[start : start + batch].cuda()
        with torch.no_grad():
            crops = module.generate(condition, generator)
        crops = torch.as_tensor(crops).detach().float().cpu().numpy()
        partial = arguments.out / f"chunk_{index:05d}.part"
        with open(partial, "wb") as handle:
            np.save(handle, crops)
        partial.rename(arguments.out / f"chunk_{index:05d}.npy")
    (arguments.out / "done").write_text("done\n")


if __name__ == "__main__":
    main()
