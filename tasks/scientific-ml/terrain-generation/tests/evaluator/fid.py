"""The FID of a set of terrain crops against reference statistics.

Each crop in metres is turned into a uint8 image by terrain.normalize_uint8 and passed, as it is,
to the 2048-feature pool layer of the Inception v3 that torchmetrics' FrechetInceptionDistance
uses (torch-fidelity's Inception v3, its weights read from TORCH_HOME offline). The
distance is torchmetrics' own Frechet distance between the two sets' means and covariances.
"""

from __future__ import annotations

import numpy as np
import torch
from torchmetrics.image.fid import NoTrainInceptionV3, _compute_fid

from terrain import normalize_uint8

FEATURES = 2048


class Features:
    """Running sums of Inception features, kept in float64."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.network = NoTrainInceptionV3(name="inception-v3-compat", features_list=[str(FEATURES)]).to(device)
        self.network.eval()
        self.total = torch.zeros(FEATURES, dtype=torch.float64, device=device)
        self.outer = torch.zeros(FEATURES, FEATURES, dtype=torch.float64, device=device)
        self.count = 0

    @torch.no_grad()
    def add(self, metres: torch.Tensor, batch: int = 100) -> torch.Tensor:
        """Add (B, 512, 512) crops in metres, and return their features."""
        found = []
        for start in range(0, metres.shape[0], batch):
            images = normalize_uint8(metres[start : start + batch].to(self.device))
            features = self.network(images).double()
            self.total += features.sum(dim=0)
            self.outer += features.T @ features
            self.count += features.shape[0]
            found.append(features)
        return torch.cat(found)

    def statistics(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.total / self.count
        covariance = (self.outer - self.count * torch.outer(mean, mean)) / (self.count - 1)
        return mean.cpu().numpy(), covariance.cpu().numpy()


def frechet(mean_a: np.ndarray, covariance_a: np.ndarray, mean_b: np.ndarray, covariance_b: np.ndarray) -> float:
    distance = _compute_fid(
        torch.from_numpy(mean_a).double(),
        torch.from_numpy(covariance_a).double(),
        torch.from_numpy(mean_b).double(),
        torch.from_numpy(covariance_b).double(),
    )
    return float(distance)
