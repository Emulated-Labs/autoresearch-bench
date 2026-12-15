"""A procedural terrain model with nothing learned: the conditioning's block means, smoothly
interpolated, plus power-law noise scaled by each block's relief.

The conditioning is the mean and the 5th percentile of the signed square root of the elevation in
4 x 4 blocks of 256 px around the crop. The block means are interpolated over the 1024 px region
and the crop's 512 px are cut from its middle. Noise with a power spectrum falling as frequency to
the power -BETA is added, scaled per pixel by the interpolated gap between the block mean and the
block 5th percentile (a measure of local relief) and faded out below sea level, then shifted so
that each 256 px block of the crop keeps its conditioned mean. The result goes back from the signed square root to metres.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

BATCH_SIZE = 64
CROP = 512
REGION = 1024
BETA = 3.2
RELIEF_SCALE = 0.5


def _noise(batch: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    frequency_y = torch.fft.fftfreq(CROP, device=device)[:, None]
    frequency_x = torch.fft.rfftfreq(CROP, device=device)[None, :]
    radius = torch.sqrt(frequency_y**2 + frequency_x**2)
    radius[0, 0] = 1.0
    amplitude = radius ** (-BETA / 2)
    amplitude[0, 0] = 0.0
    white = torch.randn(batch, CROP, CROP, generator=generator, device=device)
    field = torch.fft.irfft2(torch.fft.rfft2(white) * amplitude, s=(CROP, CROP))
    return field / field.flatten(1).std(dim=1)[:, None, None]


def generate(conditioning: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    device = conditioning.device
    means, lows = conditioning[:, :1], conditioning[:, 1:2]
    base = F.interpolate(means, size=(REGION, REGION), mode="bicubic", align_corners=False)
    relief = F.interpolate((means - lows).clamp(min=0.0), size=(REGION, REGION), mode="bilinear", align_corners=False)
    start = (REGION - CROP) // 2
    base = base[:, 0, start : start + CROP, start : start + CROP]
    relief = relief[:, 0, start : start + CROP, start : start + CROP]

    # The sea floor in the data is smooth, so the noise is faded out below sea level.
    land = torch.clamp(base / 2 + 0.5, 0.0, 1.0)
    field = base + RELIEF_SCALE * relief * land * _noise(conditioning.shape[0], generator, device)

    # Each 256 px block keeps its conditioned mean exactly.
    blocks = field.reshape(-1, 2, 256, 2, 256)
    shift = conditioning[:, 0, 1:3, 1:3] - blocks.mean(dim=(2, 4))
    field = (blocks + shift[:, :, None, :, None]).reshape(-1, CROP, CROP)
    return torch.sign(field) * field**2
