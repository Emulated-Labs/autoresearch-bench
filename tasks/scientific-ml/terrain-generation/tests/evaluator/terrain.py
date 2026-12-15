"""What a graded terrain crop is, shared by the grader, the agent's evaluate.py and the build.

A tile is 2048 x 2048 float32 elevation in metres at about 92 m per pixel. A crop is a 512 x 512
window of a tile whose surrounding 1024 x 1024 region lies inside the tile, turned by one of the 8
flips and rotations. The conditioning of a crop is read off that surrounding region, cut into 4 x 4
blocks of 256 x 256 pixels: for each block the mean and the 5th percentile of the signed square root
of the elevation, sign(h) * sqrt(|h|). The crop is the region's inner 2 x 2 blocks.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

TILE = 2048
CROP = 512
REGION = 1024
BLOCK = 256
BLOCKS = REGION // BLOCK
MARGIN = (REGION - CROP) // 2

# A tile counts as land when at least this share of its pixels is above 0 m. Crops are drawn from
# land tiles with probability LAND_WEIGHT and from the rest otherwise.
LAND_SHARE = 0.01
LAND_WEIGHT = 0.99


def signed_sqrt(metres: torch.Tensor) -> torch.Tensor:
    return torch.sign(metres) * torch.sqrt(torch.abs(metres))


def dihedral(image: np.ndarray, index: int) -> np.ndarray:
    """One of the 8 flips and rotations of the last two axes."""
    if index >= 4:
        image = image[..., ::-1]
    return np.rot90(image, k=index % 4, axes=(-2, -1))


def conditioning(region: torch.Tensor) -> torch.Tensor:
    """(B, 2, 4, 4) block means and 5th percentiles of the signed square root of (B, 1024, 1024)
    regions in metres."""
    batch = region.shape[0]
    blocks = signed_sqrt(region.float()).reshape(batch, BLOCKS, BLOCK, BLOCKS, BLOCK)
    blocks = blocks.permute(0, 1, 3, 2, 4).reshape(batch, BLOCKS, BLOCKS, BLOCK * BLOCK)
    means = blocks.mean(dim=-1)
    # torch.quantile refuses inputs over 16 M elements, so one region at a time.
    lows = torch.cat([torch.quantile(chunk, 0.05, dim=-1) for chunk in blocks.split(1)])
    return torch.stack([means, lows], dim=1)


def condition_error(samples: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    """Per sample, the mean absolute difference between the 2 x 2 block means of a (B, 512, 512)
    sample's signed square root elevation and the inner 2 x 2 block means of its conditioning."""
    batch = samples.shape[0]
    blocks = signed_sqrt(samples.float()).reshape(batch, 2, BLOCK, 2, BLOCK).mean(dim=(2, 4))
    target = condition[:, 0, 1:3, 1:3].to(blocks)
    return (blocks - target).abs().mean(dim=(1, 2))


def normalize_uint8(metres: torch.Tensor) -> torch.Tensor:
    """(B, 512, 512) metres to (B, 3, 512, 512) uint8, as the FID sees a crop: centred on the
    middle of its range and scaled by the larger of its range and 255 m, so a crop with less than
    255 m of relief keeps 1 m per grey level."""
    metres = metres.float()[:, None]
    low = torch.amin(metres, dim=(1, 2, 3), keepdim=True)
    high = torch.amax(metres, dim=(1, 2, 3), keepdim=True)
    span = torch.maximum(high - low, torch.tensor(255.0, device=metres.device))
    middle = (low + high) / 2
    grey = torch.clamp(((metres - middle) / span + 0.5) * 255, 0, 255)
    return grey.repeat(1, 3, 1, 1).to(torch.uint8)


def read_tile(path: Path) -> np.ndarray:
    import tifffile

    tile = tifffile.imread(path).astype(np.float32)
    if tile.shape != (TILE, TILE):
        raise ValueError(f"{path} is {tile.shape}, not {TILE} x {TILE}")
    return tile


def land_share(tile: np.ndarray) -> float:
    return float((tile > 0).mean())


def crop_plan(land: dict[str, bool], count: int, seed: int) -> list[tuple[str, int, int, int]]:
    """count crops as (tile name, row, column of the region's corner, flip/rotation), drawn from
    the tiles named in land (name -> is land): a land tile with probability LAND_WEIGHT, then a
    tile, an offset and one of the 8 transforms uniformly."""
    rng = np.random.default_rng(seed)
    land_names = sorted(name for name, is_land in land.items() if is_land)
    other_names = sorted(name for name, is_land in land.items() if not is_land)
    plan = []
    for _ in range(count):
        use_land = (rng.random() < LAND_WEIGHT and land_names) or not other_names
        names = land_names if use_land else other_names
        name = names[rng.integers(len(names))]
        row, column = rng.integers(0, TILE - REGION + 1, size=2)
        plan.append((name, int(row), int(column), int(rng.integers(8))))
    return plan


def regions(plan: list[tuple[str, int, int, int]], tiles: dict[str, Path]) -> Iterator[tuple[int, np.ndarray]]:
    """(index in plan, 1024 x 1024 region transformed) for every crop of the plan, reading each
    tile once."""
    by_tile: dict[str, list[int]] = {}
    for index, (name, *_) in enumerate(plan):
        by_tile.setdefault(name, []).append(index)
    for name in sorted(by_tile):
        tile = read_tile(tiles[name])
        for index in by_tile[name]:
            _, row, column, transform = plan[index]
            region = tile[row : row + REGION, column : column + REGION]
            yield index, np.ascontiguousarray(dihedral(region, transform))


def crop_of(region: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return region[..., MARGIN : MARGIN + CROP, MARGIN : MARGIN + CROP]
