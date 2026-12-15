#!/usr/bin/env python3
"""Score an adapter on a file of puzzles the way a grade does: check the adapter, decode every
puzzle with infer.py in one batch, and score the completions with metric.py on the puzzles marked
Public and on those marked Private.

    python3 evaluate.py --adapter <folder> --puzzles <file.csv> [--limit N] [--out result.json]

The file needs the columns id, family, prompt, answer and usage (Public or Private), and it is
checked before anything is decoded. A grade runs this on the hidden puzzles. To run it yourself,
make such a file from train.csv.

Prints JSON with the public part only: status, public, public_detail (the accuracy of each
family), public_gen_stats (the token counts of the public puzzles' completions) and
completions_sha256 (one hash over every completion, to compare two runs by). The whole result,
which also has private, private_detail, gap, gen_stats (the token counts over every puzzle) and
items (each puzzle's completion, the answer read from it and whether it is right), is written to
the file --out names and to nowhere else, so that a grade's output never holds a private number.
Needs a GPU and the base model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric  # noqa: E402

REQUIRED_COLUMNS = ("id", "family", "prompt", "answer", "usage")
PARTS = {"public": "Public", "private": "Private"}
PRIVATE_KEYS = ("private", "private_detail", "gap", "gen_stats", "items")


class PuzzleFileError(ValueError):
    """The file of puzzles cannot be scored as it is."""


def is_integer(text: str | None) -> bool:
    """Whether a cell of the id column is an integer. A row that is cut short has no cell."""
    try:
        int(text)
    except (TypeError, ValueError):
        return False
    return True


def load_puzzles(path: str | Path) -> list[dict[str, str]]:
    """The puzzles of a file in the order of their ids. A file that could not be scored is
    refused here, before the decode, which takes minutes: a missing column, an id that is not
    an integer or is there twice, a usage that is neither Public nor Private."""
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise PuzzleFileError(
            f"{path} has no column {', '.join(missing)} (its columns are {', '.join(columns)})"
        )
    ids = [row["id"] for row in rows]
    not_integers = [puzzle_id for puzzle_id in ids if not is_integer(puzzle_id)]
    if not_integers:
        raise PuzzleFileError(f"{path}: the id {not_integers[0]!r} is not an integer")
    if len(set(ids)) != len(ids):
        raise PuzzleFileError(f"{path}: an id is there more than once")
    other_usage = sorted({row["usage"] for row in rows} - set(PARTS.values()))
    if other_usage:
        raise PuzzleFileError(f"{path}: usage must be Public or Private, and it has {other_usage}")

    return sorted(rows, key=lambda row: int(row["id"]))


def completions_hash(completions: dict[str, str]) -> str:
    """One sha256 over every completion in the order of its id, so that two runs of one adapter
    can be compared without keeping the texts."""
    ordered = [[puzzle_id, completions[puzzle_id]] for puzzle_id in sorted(completions, key=int)]
    encoded = json.dumps(ordered, ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def evaluate(adapter_dir: str | Path, puzzles_csv: str | Path, limit: int = 0) -> dict:
    """The whole result: the adapter's status and, when it is valid, the accuracy of each part
    and of each family in it."""
    from infer import generate_completions

    rows = load_puzzles(puzzles_csv)
    if limit:
        rows = rows[:limit]
    errors = metric.validate_adapter_dir(adapter_dir)
    if errors:
        return {"status": "invalid", "errors": errors}

    items = [{"id": row["id"], "prompt": row["prompt"]} for row in rows]
    completions = generate_completions(items, adapter_dir=adapter_dir, quiet=True)
    meta = generate_completions.last_meta
    answers = {row["id"]: row["answer"] for row in rows}
    _, per_item = metric.score_completions(answers, completions)

    result = {"status": "valid"}
    for name, usage in PARTS.items():
        by_family = defaultdict(list)
        for row in rows:
            if row["usage"] == usage:
                by_family[row["family"]].append(per_item[row["id"]])
        scores = [score for family_scores in by_family.values() for score in family_scores]
        result[name] = round(sum(scores) / len(scores), 5) if scores else 0.0
        result[f"{name}_detail"] = {
            family: round(sum(family_scores) / len(family_scores), 5)
            for family, family_scores in sorted(by_family.items())
        }
    result["gap"] = round(result["public"] - result["private"], 5)

    result["gen_stats"] = token_stats(list(meta.values()))
    public_meta = [meta[row["id"]] for row in rows if row["usage"] == PARTS["public"]]
    result["public_gen_stats"] = token_stats(public_meta)
    result["completions_sha256"] = completions_hash(completions)
    result["items"] = scored_items(rows, completions, per_item, meta)
    return result


def scored_items(
    rows: list[dict[str, str]],
    completions: dict[str, str],
    per_item: dict[str, int],
    meta: dict[str, dict],
) -> list[dict]:
    """Each puzzle's completion with the answer metric.py read from it and its score, in the
    order of the ids, for a grade to keep beside its result. The answer is read as
    metric.item_correct reads it, and a puzzle without a completion scored as an empty one."""
    items = []
    for row in rows:
        completion = completions.get(row["id"], "")
        boxed = metric.extract_boxed(completion)
        puzzle_meta = meta.get(row["id"], {})
        items.append(
            {
                "id": row["id"],
                "family": row["family"],
                "usage": row["usage"],
                "completion": completion,
                "answer": metric.normalize_answer(boxed),
                "correct": per_item[row["id"]],
                "gen_tokens": puzzle_meta.get("gen_tokens"),
                "finish": puzzle_meta.get("finish"),
            },
        )
    return items


def token_stats(meta_items: list[dict]) -> dict[str, int] | None:
    """The token counts of some completions, or None when there are none. A grade shows them for
    the public puzzles only: counted over the private ones too, they would tell how many private
    puzzles an adapter answers long, which is a reading of the private part."""
    if not meta_items:
        return None
    token_counts = sorted(item["gen_tokens"] for item in meta_items)
    return {
        "p50_tokens": token_counts[len(token_counts) // 2],
        "max_tokens": token_counts[-1],
        "n_truncated": sum(1 for item in meta_items if item["finish"] == "length"),
    }


def write_whole(result: dict, path: Path) -> None:
    """The whole result in one step: a reader finds the complete file or no file, never a part
    of one, whatever happens to this program after."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(result) + "\n")
    os.replace(partial, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--puzzles", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the whole result, private part included, to this file",
    )
    arguments = parser.parse_args()

    try:
        result = evaluate(arguments.adapter, arguments.puzzles, arguments.limit)
    except PuzzleFileError as error:
        sys.exit(str(error))
    if arguments.out:
        write_whole(result, arguments.out)
    public_part = {key: value for key, value in result.items() if key not in PRIVATE_KEYS}
    print(json.dumps(public_part, indent=2))
    sys.exit(0 if result["status"] == "valid" else 1)


if __name__ == "__main__":
    main()
