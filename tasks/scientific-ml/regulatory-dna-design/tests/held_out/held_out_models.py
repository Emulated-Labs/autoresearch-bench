"""The held-out models that judge the designs, the scale they are read on, and the pool a grade
draws its starting sequences from.

This folder is the answer key. In the grading image it is readable by root only, so the process
that runs the submission's design() cannot read any of it. Only grade.py imports this module, and
grade.py imports no code from a submission.

  evaluatorA.pt, evaluatorB.pt   EvalCNN: a max-pool convolution tower
  evaluatorC.pt                  DilatedResNet: a different family (dilated residual blocks, no
                                 max-pool), which does not share the max-pool towers' blind spots
  znorm_stats.json               each model's mean and standard deviation per track, over natural
                                 sequences: the fixed scale of a z-score
  natural_peaks.npy              2,000 natural regulatory sequences, the pool a grade draws the
                                 starting sequences of a call from. They are held out: the agent's
                                 image carries a different set, so a design cannot have been
                                 searched for before the call that is graded
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from oracle import TRACKS, raw_score

HERE = Path(__file__).resolve().parent
EVALUATORS = ("evalA", "evalB", "evalC")


class EvalCNN(nn.Module):
    """Held-out evaluators A and B: a maxpool conv tower (wider kernels, global-avg-pool, no big
    FC)."""

    def __init__(self, ch=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(4, ch, 11, padding=5), nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(ch, ch, 7, padding=3), nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch, 2))

    def forward(self, x):
        return self.head(self.body(x))


class _ResBlock(nn.Module):
    def __init__(self, ch, d):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=d, dilation=d)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=d, dilation=d)
        self.b2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return torch.relu(x + h)


class DilatedResNet(nn.Module):
    """Held-out evaluator C: dilated residual blocks and no maxpool. Its receptive field is built
    differently from the maxpool towers', so a design that only fools those does not fool it."""

    def __init__(self, ch=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, ch, 7, padding=3), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(*[_ResBlock(ch, d) for d in (1, 2, 4, 8, 16)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch, 2))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


_CACHE: dict = {}


def _load() -> dict:
    """The three models, the z scale and the natural sequences, read once."""
    if _CACHE:
        return _CACHE
    torch.set_num_threads(1)
    models = {}
    for name, cls in (("evalA", EvalCNN), ("evalB", EvalCNN), ("evalC", DilatedResNet)):
        model = cls()
        weights = HERE / f"{name.replace('eval', 'evaluator')}.pt"
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        model.eval()
        models[name] = model
    znorm = json.loads((HERE / "znorm_stats.json").read_text())["stats"]
    natural = np.load(HERE / "natural_peaks.npy").tolist()
    _CACHE.update(models=models, znorm=znorm, natural=natural)
    return _CACHE


def start_pool() -> list[str]:
    """The natural sequences a grade draws the starting sequences of a call from."""
    return list(_load()["natural"])


def held_out_z(designs: list[str], track: int, evaluators: tuple[str, ...] = EVALUATORS) -> float:
    """The held-out activity of the designs on a track: each design's z-score under each of the
    named models, the minimum over the models, then the mean over the designs. The minimum is what
    makes gaming the oracle fail: a design has to hold up under every model, not only the ones that
    share the oracle's blind spots."""
    cache = _load()
    per_design_min = None
    for name in evaluators:
        raw = raw_score(cache["models"][name], designs)[:, track]
        scale = cache["znorm"][name][TRACKS[track]]
        z = (raw - scale["mean"]) / scale["std"]
        per_design_min = z if per_design_min is None else np.minimum(per_design_min, z)
    return float(np.mean(per_design_min))
