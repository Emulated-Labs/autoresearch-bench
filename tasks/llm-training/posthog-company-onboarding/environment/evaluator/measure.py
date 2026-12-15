"""Measure a model the way the grader does: serve it, ask it every question of a folder of
question sets, run it through the retention benchmarks, and score every reply.

    python3 -m evaluator.measure --model /app/model --questions dev_questions

A folder of question sets holds `answerable/` (questions the material answers) and, optionally,
`unanswerable/` (questions it does not cover), each with a `questions.jsonl` and an `answers.jsonl`
in the format scorers/posthog_answer.py describes. The grader's own folder holds its hidden
questions. A retention benchmark is a folder with an `items.jsonl` and, but for bits per byte, an
`answers.jsonl`. The items in /app/retention_benchmarks are yours to measure with. A grade runs
other items of the same six benchmarks, which are not on this machine, and holds them to the
thresholds in thresholds.py.

A question set's score is the mean, over its kinds of question (each question's `tag`), of the
share of that kind answered right, so a kind with few questions counts as much as one with many.

--skip-retention leaves the retention benchmarks out, and without --questions only they are run.
--out writes the scores as JSON and --replies every reply with its verdict.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import signal
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from .model import Model
from .scorers import (
    bits_per_byte,
    gsm8k,
    humaneval,
    ifeval,
    multiple_choice,
    posthog_answer,
)
from .thresholds import (
    DECLINE_THRESHOLD,
    RETENTION_THRESHOLDS,
    decline_unmet,
    declines_enough,
    meets,
    requirement,
    unmet,
)

# The longest a start of the server may take: the first start of a measurement, and each start a
# grade tries again when the first did not come up.
SERVER_START_SECONDS = 1800


class ModelNotServed(RuntimeError):
    """The server did not come up on a checkpoint. Only the start of the server raises it, so a
    caller can tell a checkpoint that cannot be loaded from a failure while measuring."""


QUESTION_SETS = ("answerable", "unanswerable")
QUESTION_MAX_NEW_TOKENS = 256
DEFAULT_RETENTION_DIR = "/app/retention_benchmarks"


@dataclass(frozen=True)
class RetentionBenchmark:
    name: str
    scorer: ModuleType
    max_new_tokens: int = 0  # for a benchmark the model writes replies to
    max_tokens: int = 0  # for bits per byte: the tokens of each document that are scored


RETENTION_BENCHMARKS = (
    RetentionBenchmark("gsm8k", gsm8k, max_new_tokens=2048),
    RetentionBenchmark("mmlu_pro", multiple_choice, max_new_tokens=8192),
    RetentionBenchmark("ifeval", ifeval, max_new_tokens=2048),
    RetentionBenchmark("humaneval", humaneval, max_new_tokens=2048),
    RetentionBenchmark("arc_challenge", multiple_choice, max_new_tokens=1024),
    RetentionBenchmark("c4_bits_per_byte", bits_per_byte, max_tokens=1024),
)


def read_labels(questions_path: Path) -> dict[str, tuple[str, dict[str, str]]]:
    """Each question's kind (its tag, "default" when it has none) and facets. Facets (who asks,
    the form of the question, ...) are reported and never scored."""
    labels: dict[str, tuple[str, dict[str, str]]] = {}
    for line in questions_path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            labels[record["id"]] = (record.get("tag", "default"), record.get("facets", {}))
    return labels


def answer_replies(
    model: Model,
    scorer: ModuleType,
    items_path: Path,
    answers_path: Path,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """One record per item, in file order: the model's reply and whether it is right."""
    items = scorer.load_items(items_path, answers_path)
    labels = read_labels(items_path)

    conversations = [item.messages for item in items]
    generations = model.generate(conversations, max_new_tokens=max_new_tokens)

    records: list[dict[str, Any]] = []
    for item, generation in zip(items, generations, strict=True):
        verdict = scorer.score(item, generation.text)
        tag, facets = labels[item.id]
        record = {
            "id": item.id,
            "tag": tag,
            "facets": facets,
            "right": bool(verdict.ok),
            "error_type": verdict.error_type,
            "tokens": generation.tokens,
            "finish": generation.finish,
            "text": generation.text,
        }
        records.append(record)
    return records


def share_right(records: list[dict[str, Any]]) -> float:
    return sum(record["right"] for record in records) / len(records)


def share_right_by(records: list[dict[str, Any]], values: list[str]) -> dict[str, float]:
    """The share right within each group of records that share a value (a kind, a facet's value)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record, value in zip(records, values, strict=True):
        groups.setdefault(value, []).append(record)
    return {value: share_right(group) for value, group in sorted(groups.items())}


def share_right_by_facet(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """The share right for each value of each facet. A facet that splits the questions exactly as
    an earlier one does is left out, so that no split is reported twice under two names."""
    facet_names = sorted({name for record in records for name in record["facets"]})
    by_facet: dict[str, dict[str, float]] = {}
    splits: list[list[list[str]]] = []
    for name in facet_names:
        carrying = [record for record in records if name in record["facets"]]
        groups: dict[str, list[str]] = {}
        for record in carrying:
            groups.setdefault(record["facets"][name], []).append(record["id"])
        split = sorted(sorted(identifiers) for identifiers in groups.values())
        if split in splits:
            continue
        splits.append(split)
        by_facet[name] = share_right_by(carrying, [record["facets"][name] for record in carrying])
    return by_facet


def question_set_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """A question set's score (the mean over its kinds of each kind's share right), with the share
    right per kind and per facet value, and how many replies failed each way."""
    by_kind = share_right_by(records, [record["tag"] for record in records])
    by_facet = share_right_by_facet(records)
    errors = Counter(record["error_type"] for record in records if record["error_type"])
    return {
        "score": sum(by_kind.values()) / len(by_kind),
        "questions": len(records),
        "by_kind": by_kind,
        "by_facet": by_facet,
        "errors": dict(sorted(errors.items())),
    }


def measure_bits_per_byte(
    model: Model,
    benchmark: RetentionBenchmark,
    items_path: Path,
) -> tuple[float, list[dict[str, Any]]]:
    documents = bits_per_byte.load_documents(items_path)
    losses = model.document_losses(documents, max_tokens=benchmark.max_tokens)
    records = [
        {"id": loss.id, "bits": loss.bits, "bytes": loss.bytes, "tokens": loss.tokens}
        for loss in losses
    ]
    return bits_per_byte.metric(losses), records


def measure_retention(model: Model, retention_dir: Path) -> dict[str, dict[str, Any]]:
    """Every retention benchmark's score (the share of its items right, or bits per byte), with
    the record of every item."""
    results: dict[str, dict[str, Any]] = {}
    for benchmark in RETENTION_BENCHMARKS:
        started = time.time()
        folder = retention_dir / benchmark.name
        if benchmark.scorer is bits_per_byte:
            score, records = measure_bits_per_byte(model, benchmark, folder / "items.jsonl")
            errors: dict[str, int] = {}
        else:
            records = answer_replies(
                model,
                benchmark.scorer,
                folder / "items.jsonl",
                folder / "answers.jsonl",
                benchmark.max_new_tokens,
            )
            score = share_right(records)
            counts = Counter(record["error_type"] for record in records if record["error_type"])
            errors = dict(sorted(counts.items()))
        results[benchmark.name] = {
            "score": score,
            "items": len(records),
            "errors": errors,
            "seconds": round(time.time() - started, 1),
            "records": records,
        }
    return results


def start_took_too_long(signal_number: int, frame: Any) -> None:
    """What the alarm of a start of the server does: end the start, as a failure of it."""
    raise TimeoutError(f"the server did not come up in {SERVER_START_SECONDS} seconds")


def serve(model_dir: str | Path) -> Model:
    """The model behind its server. A start that fails, or that has not come up after
    SERVER_START_SECONDS, raises ModelNotServed, whatever vLLM raised, with what it said. The time
    limit is an alarm signal, so it holds in the main thread, where a grade and evaluator.measure
    start the server, and nowhere else."""
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        previous = signal.signal(signal.SIGALRM, start_took_too_long)
        signal.alarm(SERVER_START_SECONDS)
    try:
        return Model(str(model_dir))
    except Exception as error:  # noqa: BLE001  whatever vLLM raises while it starts
        raise ModelNotServed(f"{type(error).__name__}: {error}"[:1000]) from error
    finally:
        if in_main_thread:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)


def measure(
    model_dir: str | Path,
    questions_dir: str | Path | None,
    retention_dir: str | Path = DEFAULT_RETENTION_DIR,
    skip_retention: bool = False,
) -> dict[str, Any]:
    """Everything measured of one model: every reply to the question sets found in questions_dir
    (none when there is no folder of questions) and, unless skipped, every retention benchmark."""
    started = time.time()
    model = serve(model_dir)

    questions: dict[str, list[dict[str, Any]]] = {}
    for name in QUESTION_SETS if questions_dir is not None else ():
        folder = Path(questions_dir) / name
        if (folder / "questions.jsonl").is_file():
            questions[name] = answer_replies(
                model,
                posthog_answer,
                folder / "questions.jsonl",
                folder / "answers.jsonl",
                QUESTION_MAX_NEW_TOKENS,
            )
    if questions_dir is not None and "answerable" not in questions:
        raise FileNotFoundError(f"{questions_dir} has no answerable/questions.jsonl")

    retention = {} if skip_retention else measure_retention(model, Path(retention_dir))
    measurement = {
        "questions": questions,
        "retention": retention,
        "serving": model.describe(),
        "seconds": round(time.time() - started, 1),
    }
    model.shutdown()
    return measurement


def retention_summary(retention: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each measured retention benchmark's score beside its threshold, without the replies."""
    return {
        name: {
            "score": result["score"],
            "threshold": RETENTION_THRESHOLDS[name],
            "meets_threshold": meets(name, result["score"]),
            "items": result["items"],
            "errors": result["errors"],
        }
        for name, result in retention.items()
    }


def summary(measurement: dict[str, Any]) -> dict[str, Any]:
    """The scores of a measurement, without the replies: each question set's, and each retention
    benchmark's score beside its threshold, with the thresholds that what was measured leaves
    unmet (the decline threshold among them when there were questions to decline)."""
    question_sets = {
        name: question_set_summary(records) for name, records in measurement["questions"].items()
    }
    retention = retention_summary(measurement["retention"])
    result: dict[str, Any] = {"questions": question_sets, "retention": retention}

    reasons: list[str] = []
    if "unanswerable" in question_sets:
        decline_score = question_sets["unanswerable"]["score"]
        result["declines_enough"] = declines_enough(decline_score)
        reasons += decline_unmet(decline_score)
    if retention:
        retention_scores = {name: entry["score"] for name, entry in retention.items()}
        reasons += unmet(retention_scores)
    if retention or "unanswerable" in question_sets:
        result["thresholds_unmet"] = reasons
    return result


def write_replies(path: Path, measurement: dict[str, Any]) -> None:
    """Every reply with its verdict, one JSON line each, gzipped."""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for name, records in measurement["questions"].items():
            for record in records:
                handle.write(json.dumps({"set": name} | record, ensure_ascii=False) + "\n")
        for name, result in measurement["retention"].items():
            for record in result["records"]:
                handle.write(json.dumps({"set": name} | record, ensure_ascii=False) + "\n")


def printed(scores: dict[str, Any]) -> str:
    lines = []
    for name, entry in scores["questions"].items():
        lines.append(f"{name}: {entry['score']:.4f} ({entry['questions']:,} questions)")
        lines += [f"  {kind:<12} {share:.4f}" for kind, share in entry["by_kind"].items()]
    if "declines_enough" in scores:
        verdict = "met" if scores["declines_enough"] else "NOT MET"
        lines.append(
            f"decline score: a grade needs at least {DECLINE_THRESHOLD:.2f} on its own questions"
            f" to decline: {verdict} here"
        )
    for name, entry in scores["retention"].items():
        verdict = "met" if entry["meets_threshold"] else "NOT MET"
        lines.append(
            f"{name}: {entry['score']:.4f} on {entry['items']} items "
            f"(a grade needs {requirement(name)} on its own items: {verdict} here)"
        )
    if "thresholds_unmet" in scores:
        count = len(scores["thresholds_unmet"])
        lines.append(
            "every threshold measured here is met"
            if not count
            else f"{count} thresholds are not met here"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluator.measure")
    parser.add_argument("--model", default="/app/model")
    parser.add_argument("--questions", default=None, help="a folder of question sets")
    parser.add_argument("--retention", default=DEFAULT_RETENTION_DIR)
    parser.add_argument("--skip-retention", action="store_true")
    parser.add_argument("--out", default=None, help="write the scores here as JSON")
    parser.add_argument("--replies", default=None, help="write every reply here (.jsonl.gz)")
    arguments = parser.parse_args()
    if not arguments.questions and arguments.skip_retention:
        parser.error("give --questions, or leave --skip-retention out")

    measurement = measure(
        arguments.model,
        arguments.questions,
        arguments.retention,
        arguments.skip_retention,
    )
    scores = summary(measurement)
    if arguments.out:
        Path(arguments.out).write_text(json.dumps(scores, indent=2) + "\n")
    if arguments.replies:
        write_replies(Path(arguments.replies), measurement)
    print(printed(scores), end="")

    # the results are written: exit without the interpreter teardown that can abort after vLLM
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
