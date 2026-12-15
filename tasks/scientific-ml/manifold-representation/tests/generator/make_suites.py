#!/usr/bin/env python3
"""Make a set: one draw of the nine suites, each written as a folder of arrays.

    python make_suites.py --out <folder> --seed <a long random integer> --neural-families 0,1,4,5

A set is what a program is developed on or graded on. Every suite in it has objects, frames and
rows of its own, drawn from the suite's base seed plus --seed. A suite keeps its dimension and
its numbers of rows from set to set, and its number of objects is drawn for each set, so that
number cannot be read off the shape of the data. --neural-families names the four families of
the coordinate bank that the suite with clouds of network activations draws on, so that the
graded sets can use families the dev sets never show.

--seed is a random integer of at least 96 bits (128 is what the Dockerfiles use), and a shorter
one is refused. A set's truth holds draws of its random streams (the two orders below are the
first draws of two of them), so a seed short enough to search for could be found from a set's
own files, and with it and a copy of this generator any set could be made again. Every stream
is seeded with a Python integer derived from the whole seed (a sum, a product or a pair), which
NumPy takes at any size, so no part of a seed is dropped.

    <folder>/<suite>/
      config.json   what fit and transform are handed
      train.npz     x (n_train, d) float32: the rows fit is given
      match.npz     x (n_match, d) float32: evaluation rows, used to pair learned objects with true ones
      score.npz     x (n_score, d) float32: evaluation rows, the ones that are scored
      truth.npz     what the rows of match.npz and score.npz are made of:
        match_active, score_active                (rows, objects) bool
        match_contributions, score_contributions  (rows, objects, d) float32
        match_pair_id, score_pair_id              (rows,) int32, -1 for a row in no pair
        match_changed_factor, score_changed_factor  (rows,) int32, -1 for a row in no pair
        permutation                               (n_score,) int64
        mixing_order                              (n_match + n_score,) int64

This file and the modules beside it are the only place that knows how a suite is made. They run
when an image is built and are in no finished image: a program gets sets as arrays, never the
generator. The graded sets are made from seeds that only tests/Dockerfile holds.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from specs import SUITES, SuiteSpec
from zoo import Dataset, build_dataset

# Offsets from a suite's seed for the two orders a grade checks a transform with: the scored
# rows permuted, and the scored rows mixed among the matching rows.
PERMUTATION_OFFSET = 701
MIXING_OFFSET = 907
# A suite of a set has up to this many objects fewer or more than the suite's base number.
OBJECT_SPREAD = 3
# The fewest bits a set's seed may have: too many to search for.
SEED_BITS = 96


def drawn_spec(base: SuiteSpec, set_seed: int, neural_families: tuple[int, ...]) -> SuiteSpec:
    """A suite as one set has it: the base settings, a seed of its own, its own number of
    objects and, where the suite has clouds of network activations, the set's families."""
    seed = base.seed + set_seed
    count_rng = np.random.default_rng([seed, OBJECT_SPREAD])
    shift = int(count_rng.integers(-OBJECT_SPREAD, OBJECT_SPREAD + 1))
    families = neural_families if base.empirical_families else ()
    if len(families) != len(base.empirical_families):
        raise ValueError(f"{base.name} takes {len(base.empirical_families)} neural families")
    return replace(base, seed=seed, n_factors=base.n_factors + shift, empirical_families=families)


def program_config(spec: SuiteSpec) -> dict[str, object]:
    """What a program may know about a suite when it fits and transforms."""
    return {
        "schema_version": "1.0",
        "ambient_dim": spec.ambient_dim,
        "max_features": spec.max_features,
        "train_rows": spec.n_train,
        "predictions_file": "predictions.npz",
    }


def write_suite(dataset: Dataset, folder: Path) -> None:
    """One suite as the evaluator reads it. The truth goes in a file of its own, so that a grading
    image can keep it from the account a program runs under."""
    spec = dataset.spec
    folder.mkdir(parents=True, exist_ok=True)

    config_text = json.dumps(program_config(spec), sort_keys=True) + "\n"
    (folder / "config.json").write_text(config_text)
    np.savez(folder / "train.npz", x=dataset.train.x)
    np.savez(folder / "match.npz", x=dataset.match.x)
    np.savez(folder / "score.npz", x=dataset.score.x)

    permutation_rng = np.random.default_rng(spec.seed + PERMUTATION_OFFSET)
    mixing_rng = np.random.default_rng(spec.seed + MIXING_OFFSET)
    np.savez_compressed(
        folder / "truth.npz",
        match_active=dataset.match.active,
        match_contributions=dataset.match.contributions,
        match_pair_id=dataset.match.pair_id,
        match_changed_factor=dataset.match.changed_factor,
        score_active=dataset.score.active,
        score_contributions=dataset.score.contributions,
        score_pair_id=dataset.score.pair_id,
        score_changed_factor=dataset.score.changed_factor,
        permutation=permutation_rng.permutation(spec.n_score),
        mixing_order=mixing_rng.permutation(spec.n_match + spec.n_score),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--neural-families", required=True, help="four families of the coordinate bank, as 0,1,4,5")
    arguments = parser.parse_args()
    neural_families = tuple(int(family) for family in arguments.neural_families.split(","))
    if arguments.seed.bit_length() < SEED_BITS:
        raise SystemExit(f"--seed has {arguments.seed.bit_length()} bits, and a set's seed needs {SEED_BITS} or more")

    for name, base in SUITES.items():
        spec = drawn_spec(base, arguments.seed, neural_families)
        dataset = build_dataset(spec)
        write_suite(dataset, arguments.out / name)
        print(
            f"{name}: {spec.n_factors} objects in {spec.ambient_dim} dimensions, "
            f"{spec.n_train} training, {spec.n_match} matching and {spec.n_score} scoring rows",
            flush=True,
        )


if __name__ == "__main__":
    main()
