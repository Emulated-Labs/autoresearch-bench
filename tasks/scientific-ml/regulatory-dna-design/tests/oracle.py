"""The activity model a grade hands to design(), and how it is loaded.

The agent is given this same model for development, behind the scoring service in its own
container. A grade keeps it in a process of its own as well (oracle_server.py), so the process that
runs a submission's design() never holds it: that process cannot read oracle.pth, cannot take
gradients through the weights and cannot change the count of what it has spent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WEIGHTS = Path(__file__).resolve().parent / "oracle.pth"
TRACKS = ("Dev", "Hk")
INPUT_LENGTH = 249
_BASE_INDEX = {base: index for index, base in enumerate("ACGT")}


class DeepSTARR(nn.Module):
    """DeepSTARR (Basset-style 4-conv + 2-FC), 249bp -> (Dev, Hk)."""

    def __init__(self, length=INPUT_LENGTH):
        super().__init__()

        def blk(i, o, k):
            return [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]

        self.body = nn.Sequential(*blk(4, 256, 7), *blk(256, 60, 3), *blk(60, 60, 5), *blk(60, 120, 3))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(120 * (length // 16), 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, 2))

    def forward(self, x):
        return self.head(self.body(x))


def onehot(sequences: list[str]) -> torch.Tensor:
    """The sequences as a (len(sequences), 4, INPUT_LENGTH) tensor, one channel per base."""
    encoded = np.zeros((len(sequences), 4, INPUT_LENGTH), np.float32)
    for row, sequence in enumerate(sequences):
        for position, base in enumerate(sequence[:INPUT_LENGTH]):
            if base in _BASE_INDEX:
                encoded[row, _BASE_INDEX[base], position] = 1.0
    return torch.from_numpy(encoded)


@torch.no_grad()
def raw_score(model: nn.Module, sequences: list[str], batch_size: int = 512) -> np.ndarray:
    """The model's output for each sequence, shape (len(sequences), n_tracks)."""
    scores = []
    for start in range(0, len(sequences), batch_size):
        batch = list(sequences[start:start + batch_size])
        scores.append(model(onehot(batch)).numpy())
    return np.concatenate(scores, axis=0)


def load_model() -> DeepSTARR:
    """The activity model on one CPU thread, in eval mode. Only the oracle service and the trusted
    half of a grade call this: a submission reaches the model over a socket and no other way."""
    torch.set_num_threads(1)
    model = DeepSTARR()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()
    return model
