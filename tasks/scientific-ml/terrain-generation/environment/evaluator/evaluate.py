"""Measure a model folder the way a grade does, on tiles you choose.

    python3 /app/evaluator/evaluate.py --model /app/model --tiles <folder of .tif> [--names <file>]
        [--count 2000] [--seed 0] [--bank-names <file>] [--time-limit 2400]

Crops and their conditionings are drawn from the tiles (all .tif in --tiles, or those named one
per line in --names) as terrain.crop_plan draws them. The real side is --count crops from one draw
and the model is asked for --count crops on the conditionings of a second draw, through
run_sample.py in a process of its own, as in a grade. It prints the FID, the conditioning error
(the grade allows at most 2% of crops over 5.0) and, with --bank-names, the copy check against
those tiles (a grade checks against every training tile with at least 1% land and allows at most 10 of 192 matches over 0.9).

A grade uses 10,000 crops per part and held-out tiles you do not have, so a number here is on its
own scale: FID falls as the count grows, and tiles you trained on flatter it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import copycheck  # noqa: E402
import measure  # noqa: E402
from fid import Features, frechet  # noqa: E402
from terrain import conditioning, crop_of, crop_plan, land_share, read_tile, regions  # noqa: E402

CONDITION_TOLERANCE = 5.0
COPY_THRESHOLD = 0.9


def tile_names(folder: Path, names: Path | None) -> dict[str, Path]:
    tiles = {path.stem: path for path in sorted(folder.glob("*.tif"))}
    if names is not None:
        wanted = [line.strip().removesuffix(".tif") for line in names.read_text().splitlines() if line.strip()]
        tiles = {name: tiles[name] for name in wanted}
    return tiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument("--tiles", type=Path, default=Path("/app/data/train"))
    parser.add_argument("--names", type=Path)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bank-names", type=Path)
    parser.add_argument("--time-limit", type=float, default=2400)
    arguments = parser.parse_args()

    tiles = tile_names(arguments.tiles, arguments.names)
    land = {name: land_share(read_tile(path)) >= 0.01 for name, path in tiles.items()}
    real_plan = crop_plan(land, arguments.count, arguments.seed)
    fake_plan = crop_plan(land, arguments.count, arguments.seed + 1)

    real = Features()
    for _, region in regions(real_plan, tiles):
        real.add(torch.from_numpy(np.ascontiguousarray(crop_of(region)))[None])
    conditions = np.zeros((arguments.count, 2, 4, 4), dtype=np.float32)
    for index, region in regions(fake_plan, tiles):
        conditions[index] = conditioning(torch.from_numpy(region)[None])[0].numpy()

    with tempfile.TemporaryDirectory() as work:
        condition_file = Path(work) / "conditions.npy"
        np.save(condition_file, conditions)
        out = Path(work) / "out"
        command = [sys.executable, str(HERE / "run_sample.py"), "--model", str(arguments.model),
                   "--conditions", str(condition_file), "--out", str(out), "--seed", str(arguments.seed)]
        started = time.time()
        process = subprocess.Popen(command)
        try:
            collected = measure.collect(process, out, conditions, np.zeros(arguments.count, dtype=int), ["all"],
                                        started + arguments.time_limit)
        finally:
            process.kill()
        seconds = time.time() - started

    mean, covariance = collected["features"]["all"].statistics()
    real_mean, real_covariance = real.statistics()
    errors = collected["errors"]
    print(f"FID ({arguments.count} crops): {frechet(mean, covariance, real_mean, real_covariance):.4f}")
    print(f"sampling: {seconds:.0f} s")
    print(f"conditioning error: median {np.median(errors):.3f}, p99 {np.percentile(errors, 99):.3f}, "
          f"{(errors > CONDITION_TOLERANCE).mean():.2%} over {CONDITION_TOLERANCE}")

    if arguments.bank_names is not None:
        bank_tiles = tile_names(arguments.tiles, arguments.bank_names)
        maps = copycheck.build_maps([read_tile(path) for path in bank_tiles.values()])
        bank = copycheck.Bank(maps)
        kept = collected["kept"]
        crops = torch.from_numpy(np.stack([kept[index] for index in sorted(kept)]))
        scores = [item["match"] for item in copycheck.check(bank, crops) if item["match"] is not None]
        over = sum(1 for value in scores if value > COPY_THRESHOLD)
        best = f"{max(scores):.3f}" if scores else "none"
        print(f"copy check: {len(kept)} crops checked, {len(scores)} with detail, best match {best}, {over} over {COPY_THRESHOLD}")


if __name__ == "__main__":
    main()
