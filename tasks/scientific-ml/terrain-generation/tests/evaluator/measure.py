"""Read the crops run_sample.py writes as they come, check them and measure them, shared by the
grade and evaluate.py.

For every chunk, in order: the crops must be finite float32 of shape (B, 512, 512), B at least 1,
and together cover the conditionings exactly. Each crop's Inception features go to the running
statistics of its part (public or private in a grade, one part in evaluate.py), its conditioning
error (terrain.condition_error) is kept, and the crops with the most detail are kept for the copy
check, with a random few more.
"""

from __future__ import annotations

import heapq
import os
import stat
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import copycheck
from fid import Features
from terrain import CROP, condition_error

POLL_SECONDS = 0.05


class Bad(Exception):
    """What the model's process wrote is not what a grade accepts."""


class OutOfTime(Exception):
    pass


def read_chunk(path: Path) -> np.ndarray:
    try:
        # Opened without following a link and only as a plain file: the folder is the model
        # account's, and the grade reads it as root.
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise Bad(f"{path.name} is not a plain file")
            crops = np.load(handle, allow_pickle=False)
    except Bad:
        raise
    except Exception as problem:  # noqa: BLE001  a chunk that cannot be read is the model's fault
        raise Bad(f"{path.name} could not be read as a numpy array ({type(problem).__name__})") from None
    if crops.dtype != np.float32 or crops.ndim != 3 or crops.shape[1:] != (CROP, CROP) or crops.shape[0] < 1:
        raise Bad(f"{path.name} holds {crops.dtype} {crops.shape}, not float32 (B, {CROP}, {CROP})")
    if not np.isfinite(crops).all():
        raise Bad(f"{path.name} holds values that are not finite")
    return crops


def collect(
    process: subprocess.Popen,
    out: Path,
    conditions: np.ndarray,
    parts: np.ndarray,
    part_names: list[str],
    deadline: float,
    keep_detailed: int = 128,
    keep_random: int = 64,
    seed: int = 0,
) -> dict:
    """Consume the model's chunks until it is done. Raises Bad for output a grade rejects and
    OutOfTime when the deadline passes first."""
    features = {name: Features() for name in part_names}
    errors = np.zeros(len(conditions), dtype=np.float64)
    detailed: list[tuple[float, int, np.ndarray]] = []
    rng = np.random.default_rng(seed)
    random_picks = set(rng.choice(len(conditions), min(keep_random, len(conditions)), replace=False).tolist())
    randoms: dict[int, np.ndarray] = {}
    position = 0
    index = 0
    while True:
        chunk = out / f"chunk_{index:05d}.npy"
        if chunk.exists():
            crops = read_chunk(chunk)
            chunk.unlink()
            if position + crops.shape[0] > len(conditions):
                raise Bad("the model wrote more crops than there are conditionings")
            span = slice(position, position + crops.shape[0])
            tensor = torch.from_numpy(crops).cuda()
            errors[span] = condition_error(tensor, torch.from_numpy(conditions[span]).cuda()).cpu().numpy()
            for name_index, name in enumerate(part_names):
                mask = torch.from_numpy(parts[span] == name_index).cuda()
                if mask.any():
                    features[name].add(tensor[mask])
            amounts = copycheck.detail(tensor).flatten(1).std(dim=1).cpu().numpy()
            for offset, amount in enumerate(amounts):
                item = (float(amount), position + offset, crops[offset])
                if len(detailed) < keep_detailed:
                    heapq.heappush(detailed, item)
                elif item[0] > detailed[0][0]:
                    heapq.heapreplace(detailed, item)
                if position + offset in random_picks:
                    randoms[position + offset] = crops[offset]
            position += crops.shape[0]
            index += 1
            continue
        if (out / "done").exists() and not chunk.exists():
            break
        if process.poll() is not None and not chunk.exists() and not (out / "done").exists():
            raise Bad(f"the model's process ended with exit code {process.returncode} before it was done")
        if time.time() > deadline:
            raise OutOfTime()
        time.sleep(POLL_SECONDS)
    if position != len(conditions):
        raise Bad(f"the model wrote {position} crops for {len(conditions)} conditionings")
    kept = {position: crop for _, position, crop in detailed}
    kept.update(randoms)
    return {"features": features, "errors": errors, "kept": kept}
