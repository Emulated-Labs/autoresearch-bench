"""Competition mathematics: the benchmark adapter. Everything the static runner and the judge need
from this benchmark, and nothing about the model.

    NAME, INFERENCE_ADAPTER, PROTOCOL
    load_items(items_path, answers_path)
    request(item) -> Request
    score_item(item, output) -> ItemResult
    aggregate(results) -> (primary_metric, metrics, details)
    run(model, items_path, answers_path, limit) -> BenchmarkResult
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.contracts import BenchmarkResult, ItemResult, Output, Protocol, Request
from evaluation.static import run_static
from inference.client import Model

from . import benchmark as math_competition

NAME = "math_competition"
INFERENCE_ADAPTER = "gemma"
PROTOCOL = Protocol.from_dict(
    json.loads((Path(__file__).resolve().parent / "protocol.json").read_text())
)

load_items = math_competition.load_items


def request(item: math_competition.Item) -> Request:
    """The problem as the single user message. This benchmark declares no tools, so the template
    renders a plain conversation."""
    return Request(id=item.id, messages=tuple(item.messages), tools=None)


def score_item(item: math_competition.Item, output: Output) -> ItemResult:
    verdict = math_competition.score(item, output.text)
    return ItemResult(
        id=item.id,
        category=item.category,
        ok=verdict.ok,
        error_type=verdict.error_type,
        error=list(verdict.error),
        output=output,
    )


def _accuracy_table(pairs: list[tuple[str, bool]]) -> dict[str, dict[str, Any]]:
    """Counts and accuracy per label, for any labelling of the same items."""
    n_items: Counter[str] = Counter()
    n_correct: Counter[str] = Counter()
    for label, ok in pairs:
        n_items[label] += 1
        n_correct[label] += int(ok)

    return {
        label: {
            "n": n_items[label],
            "correct": n_correct[label],
            "accuracy": round(n_correct[label] / n_items[label], 4),
        }
        for label in sorted(n_items)
    }


def aggregate(results: list[ItemResult]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The primary metric is item accuracy over the whole set, which is what every MATH
    leaderboard reports. The subject and the level of each problem are both carried in its
    category label, so they are split apart here into the two breakdowns the report names, and
    neither carries any weight in the metric."""
    subjects: list[tuple[str, bool]] = []
    levels: list[tuple[str, bool]] = []
    for result in results:
        subject, level = math_competition.category_parts(result.category)
        subjects.append((subject, result.ok))
        levels.append((level, result.ok))

    total = len(results)
    item_accuracy = round(sum(1 for result in results if result.ok) / max(1, total), 6)
    n_answered = sum(1 for result in results if result.error_type != "no_answer")
    n_boxed = sum(
        1
        for result in results
        if result.output and math_competition.extract_boxed(result.output.text) is not None
    )

    primary_metric = {
        "name": PROTOCOL.metric["name"],
        "value": item_accuracy,
        "direction": PROTOCOL.metric["direction"],
    }
    metrics = {
        "item_accuracy": item_accuracy,
        "per_subject": _accuracy_table(subjects),
        "per_level": _accuracy_table(levels),
        "answered": round(n_answered / max(1, total), 4),
        "boxed": round(n_boxed / max(1, total), 4),
        "n_answered": n_answered,
    }
    details = {
        "per_category": _accuracy_table([(result.category, result.ok) for result in results])
    }
    return primary_metric, metrics, details


def run(
    model: Model,
    items_path: str | Path,
    answers_path: str | Path | None = None,
    limit: int | None = None,
) -> BenchmarkResult:
    """Decode and score one file of problems. The process that compares answers with sympy is
    started first, so that a machine that cannot start it fails here and not after the decode."""
    math_competition.COMPARISONS.start()
    return run_static(sys.modules[__name__], model, items_path, answers_path, limit)
