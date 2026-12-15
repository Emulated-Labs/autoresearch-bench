"""Is a generated crop a copy of terrain in the training tiles?

Both sides are compared as detail: the signed square root of the elevation, averaged over 4 x 4
pixels, minus its own Gaussian blur (sigma 4 at that scale, so about 1.5 km). A crop becomes a
128 x 128 template and a training tile a 512 x 512 map, and the template is matched against every
map at every offset where it fits wholly, in each of the 8 flips and rotations, by normalized
cross-correlation (both sides with their window's mean removed). A copy of a training tile scores
close to 1 at the offset it was cut from. Real terrain that was never copied scores far lower
(README.md has the measurements).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from terrain import signed_sqrt

POOL = 4
SIGMA = 4.0
# A template with less detail than this (root mean square, in square root metres) has nothing to
# match on and is not checked: open ocean is smooth everywhere.
MIN_DETAIL = 0.05


def _blur(image: torch.Tensor) -> torch.Tensor:
    radius = int(3 * SIGMA)
    position = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-(position**2) / (2 * SIGMA**2))
    kernel = kernel / kernel.sum()
    padded = F.pad(image[:, None], (radius, radius, radius, radius), mode="reflect")
    rows = F.conv2d(padded, kernel.view(1, 1, 1, -1))
    return F.conv2d(rows, kernel.view(1, 1, -1, 1))[:, 0]


def detail(metres: torch.Tensor) -> torch.Tensor:
    """(B, H, W) metres to (B, H / 4, W / 4) detail."""
    pooled = F.avg_pool2d(signed_sqrt(metres.float())[:, None], POOL)[:, 0]
    return pooled - _blur(pooled)


class Bank:
    """The training tiles' detail maps, held in the frequency domain on the GPU."""

    def __init__(self, maps: torch.Tensor, device: str = "cuda") -> None:
        self.maps = maps.to(device=device, dtype=torch.float32)
        self.size = self.maps.shape[-1]
        self.spectra = torch.fft.rfft2(self.maps)
        self.squares = torch.fft.rfft2(self.maps**2)
        self.energies: dict[int, torch.Tensor] = {}

    def energy(self, side: int) -> torch.Tensor:
        """Per map and offset, the norm of the map's window of this side with its mean removed."""
        if side not in self.energies:
            valid = self.size - side + 1
            window = torch.zeros(self.size, self.size, device=self.maps.device)
            window[:side, :side] = 1
            spectrum = torch.conj(torch.fft.rfft2(window))
            sums = torch.fft.irfft2(self.spectra * spectrum, s=(self.size, self.size))[:, :valid, :valid]
            squares = torch.fft.irfft2(self.squares * spectrum, s=(self.size, self.size))[:, :valid, :valid]
            self.energies[side] = torch.sqrt(torch.clamp(squares - sums**2 / (side * side), min=1e-8))
        return self.energies[side]

    @torch.no_grad()
    def best_match(self, template: torch.Tensor) -> tuple[float, int]:
        """The highest normalized cross-correlation of one (128, 128) detail template, over every
        map, offset and flip or rotation, and the map it came from."""
        side = template.shape[-1]
        valid = self.size - side + 1
        energy = self.energy(side)

        best, where = -1.0, -1
        for index in range(8):
            turned = torch.rot90(template if index < 4 else torch.flip(template, dims=[-1]), k=index % 4, dims=(-2, -1))
            centred = turned - turned.mean()
            norm = torch.linalg.vector_norm(centred)
            padded = torch.zeros(self.size, self.size, device=self.maps.device)
            padded[:side, :side] = centred
            spectrum = torch.conj(torch.fft.rfft2(padded))
            correlation = torch.fft.irfft2(self.spectra * spectrum, s=(self.size, self.size))[:, :valid, :valid]
            # A window with almost no detail (sea floor inside a land tile) has nothing to match,
            # and dividing by its near-zero energy would only amplify rounding.
            score = torch.where(energy > MIN_DETAIL * side, correlation / (energy * norm), torch.zeros_like(correlation))
            value, flat = score.flatten().max(dim=0)
            if float(value) > best:
                best, where = float(value), int(flat) // (valid * valid)
        return best, where


def rms(template: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((template - template.mean()) ** 2)))


def check(bank: Bank, samples: torch.Tensor, device: str = "cuda") -> list[dict]:
    """For each (512, 512) sample in metres: its detail's root mean square and, when it has enough
    detail to match, its best match in the bank."""
    templates = detail(samples.to(device))
    results = []
    for template in templates:
        amount = rms(template)
        if amount < MIN_DETAIL or not math.isfinite(amount):
            results.append({"detail": amount, "match": None, "tile": None})
            continue
        match, tile = bank.best_match(template)
        results.append({"detail": amount, "match": match, "tile": tile})
    return results


def build_maps(tiles: list[np.ndarray], device: str = "cuda") -> torch.Tensor:
    """Detail maps of whole 2048 x 2048 tiles, as float16 on the CPU."""
    maps = [detail(torch.from_numpy(tile)[None].to(device))[0].half().cpu() for tile in tiles]
    return torch.stack(maps)
