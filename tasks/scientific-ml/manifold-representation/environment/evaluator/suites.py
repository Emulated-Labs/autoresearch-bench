"""A suite as it is on disk: the rows a program is given, and the truth its outputs are scored
against.

A set is a folder of nine suites. Each suite is a folder of arrays (/app/data/README.md describes
them): train.npz, match.npz and score.npz hold rows, config.json is what the two programs are
handed, and truth.npz says which objects are active in each evaluation row and what each one
adds to it. A program never reads truth.npz: in a grade it is readable by root alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUITE_FILES = ("config.json", "train.npz", "match.npz", "score.npz", "truth.npz")


@dataclass(frozen=True)
class Split:
    """Evaluation rows with their truth. `active` is (rows, objects), `contributions` is
    (rows, objects, d), and a row of a counterfactual pair names its pair and the one object
    that differs between the two rows (-1 for a row in no pair)."""

    x: np.ndarray
    active: np.ndarray
    contributions: np.ndarray
    pair_id: np.ndarray
    changed_factor: np.ndarray


@dataclass(frozen=True)
class Suite:
    """One suite of a set. `permutation` and `mixing_order` are the two orders a grade checks a
    transform with: the scoring rows permuted, and the scoring rows mixed among the matching
    rows."""

    name: str
    config: dict[str, object]
    train: np.ndarray
    match: Split
    score: Split
    permutation: np.ndarray
    mixing_order: np.ndarray

    @property
    def true_objects(self) -> int:
        return self.score.active.shape[1]


def suite_folders(set_folder: Path) -> list[Path]:
    """The suites of a set, in name order."""
    folders = [path for path in sorted(set_folder.iterdir()) if (path / "config.json").is_file()]
    if not folders:
        raise FileNotFoundError(f"{set_folder} holds no suite")
    return folders


def load_split(folder: Path, truth: np.lib.npyio.NpzFile, name: str) -> Split:
    """The matching or the scoring rows of a suite, with their truth."""
    with np.load(folder / f"{name}.npz", allow_pickle=False) as rows:
        x = rows["x"]
    return Split(
        x=x,
        active=truth[f"{name}_active"],
        contributions=truth[f"{name}_contributions"],
        pair_id=truth[f"{name}_pair_id"],
        changed_factor=truth[f"{name}_changed_factor"],
    )


def load_suite(folder: Path) -> Suite:
    """One suite from its folder. Raises FileNotFoundError when a file of it is missing."""
    for name in SUITE_FILES:
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder / name} is missing")

    config = json.loads((folder / "config.json").read_text())
    with np.load(folder / "train.npz", allow_pickle=False) as rows:
        train = rows["x"]
    with np.load(folder / "truth.npz", allow_pickle=False) as truth:
        match = load_split(folder, truth, "match")
        score = load_split(folder, truth, "score")
        permutation = truth["permutation"]
        mixing_order = truth["mixing_order"]

    return Suite(
        name=folder.name,
        config=config,
        train=train,
        match=match,
        score=score,
        permutation=permutation,
        mixing_order=mixing_order,
    )
