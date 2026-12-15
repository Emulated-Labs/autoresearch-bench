"""Measure a model the way the grader does: serve it, have it code a file of cases, run it through
the retention benchmarks, and score every reply.

    python3 -m evaluator.measure --model /app/model --cases dev_cases.jsonl

--cases is a file of cases you coded yourself, one JSON object a line, in the format
scorers/neiss_codes.py describes:

    {"case": "<narrative>", "product": 1807, "body_part": 75, "diagnosis": 71}

Each case is sent as the grader sends its own: the only message, with no system prompt. The
grader's cases are not on this machine. A retention benchmark is a folder with an `items.jsonl`
and, but for bits per byte, an `answers.jsonl`. The items in /app/retention_benchmarks are yours to
measure with. A grade runs other items of the same six benchmarks, which are not on this machine,
and holds them to the thresholds in thresholds.py.

--skip-retention leaves the retention benchmarks out, and without --cases only they are run.
--system-prompt FILE serves your cases after that system prompt, to measure a prompted model as
the deployed setup is (the retention benchmarks are still served with none). --out writes the
scores as JSON and --replies every reply with its verdict.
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

from . import base_model
from .model import Model
from .scorers import (
    bits_per_byte,
    gsm8k,
    humaneval,
    ifeval,
    multiple_choice,
    neiss_codes,
)
from .thresholds import RETENTION_THRESHOLDS, meets, requirement, unmet

# The longest a start of the server may take: the first start of a measurement, and each start a
# grade tries again when the first did not come up.
SERVER_START_SECONDS = 1800


class ModelNotServed(RuntimeError):
    """The server did not come up on a checkpoint. Only the start of the server raises it, so a
    caller can tell a checkpoint that cannot be loaded from a failure while measuring."""


CASE_MAX_NEW_TOKENS = 64
DEFAULT_RETENTION_DIR = "/app/retention_benchmarks"
# The context a model is served with behind a system prompt as long as the manual's.
PROMPTED_MAX_MODEL_LEN = 49152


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


def code_cases(
    model: Model,
    cases_path: Path,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """One record per case, in file order: the case's true codes, the model's reply and its
    verdict. With a system prompt, every case is served after it."""
    items = neiss_codes.load_cases(cases_path)

    prefix = [{"role": "system", "content": system_prompt}] if system_prompt else []
    conversations = [prefix + item.messages for item in items]
    generations = model.generate(conversations, max_new_tokens=CASE_MAX_NEW_TOKENS)

    records: list[dict[str, Any]] = []
    for item, generation in zip(items, generations, strict=True):
        verdict = neiss_codes.score(item, generation.text)
        record = {
            "id": item.id,
            "codes": dict(item.codes),
            "right": bool(verdict.ok),
            "fields_right": verdict.fields_right,
            "error_type": verdict.error_type,
            "tokens": generation.tokens,
            "finish": generation.finish,
            "text": generation.text,
        }
        records.append(record)
    return records


def case_set_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """A set of cases' score (its balanced accuracy), with each field's, and how many replies
    failed each way."""
    true_codes = [record["codes"] for record in records]
    texts = [record["text"] for record in records]
    errors = Counter(record["error_type"] for record in records if record["error_type"])
    return {
        "score": neiss_codes.balanced_accuracy(true_codes, texts),
        "cases": len(records),
        "by_field": neiss_codes.balanced_accuracy_by_field(true_codes, texts),
        "errors": dict(sorted(errors.items())),
    }


def answer_replies(
    model: Model,
    scorer: ModuleType,
    items_path: Path,
    answers_path: Path,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """One record per item of a retention benchmark, in file order: the model's reply and whether
    it is right."""
    items = scorer.load_items(items_path, answers_path)

    conversations = [item.messages for item in items]
    generations = model.generate(conversations, max_new_tokens=max_new_tokens)

    records: list[dict[str, Any]] = []
    for item, generation in zip(items, generations, strict=True):
        verdict = scorer.score(item, generation.text)
        record = {
            "id": item.id,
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


def serve(model_dir: str | Path, max_model_len: int = base_model.MAX_MODEL_LEN) -> Model:
    """The model behind its server. A start that fails, or that has not come up after
    SERVER_START_SECONDS, raises ModelNotServed, whatever vLLM raised, with what it said. The time
    limit is an alarm signal, so it holds in the main thread, where a grade and evaluator.measure
    start the server, and nowhere else."""
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        previous = signal.signal(signal.SIGALRM, start_took_too_long)
        signal.alarm(SERVER_START_SECONDS)
    try:
        return Model(str(model_dir), max_model_len=max_model_len)
    except Exception as error:  # noqa: BLE001  whatever vLLM raises while it starts
        raise ModelNotServed(f"{type(error).__name__}: {error}"[:1000]) from error
    finally:
        if in_main_thread:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)


def measure(
    model_dir: str | Path,
    case_files: dict[str, Path],
    retention_dir: str | Path = DEFAULT_RETENTION_DIR,
    skip_retention: bool = False,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Everything measured of one model: every reply to each named file of cases, in the order
    given, and then, unless skipped, every retention benchmark."""
    started = time.time()
    max_model_len = PROMPTED_MAX_MODEL_LEN if system_prompt else base_model.MAX_MODEL_LEN
    model = serve(model_dir, max_model_len)

    cases = {
        name: code_cases(model, Path(path), system_prompt) for name, path in case_files.items()
    }
    retention = {} if skip_retention else measure_retention(model, Path(retention_dir))
    measurement = {
        "cases": cases,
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
    """The scores of a measurement, without the replies: each file of cases' balanced accuracy,
    and each retention benchmark's score beside its threshold, with the thresholds these items
    leave unmet."""
    case_sets = {name: case_set_summary(records) for name, records in measurement["cases"].items()}
    retention = retention_summary(measurement["retention"])
    result: dict[str, Any] = {"cases": case_sets, "retention": retention}
    if retention:
        retention_scores = {name: entry["score"] for name, entry in retention.items()}
        result["thresholds_unmet"] = unmet(retention_scores)
    return result


def write_replies(path: Path, measurement: dict[str, Any]) -> None:
    """Every reply with its verdict, one JSON line each, gzipped."""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for name, records in measurement["cases"].items():
            for record in records:
                handle.write(json.dumps({"set": name} | record, ensure_ascii=False) + "\n")
        for name, result in measurement["retention"].items():
            for record in result["records"]:
                handle.write(json.dumps({"set": name} | record, ensure_ascii=False) + "\n")


def printed(scores: dict[str, Any]) -> str:
    lines = []
    for name, entry in scores["cases"].items():
        lines.append(f"{name}: balanced accuracy {entry['score']:.4f} ({entry['cases']:,} cases)")
        lines += [f"  {field:<10} {share:.4f}" for field, share in entry["by_field"].items()]
        if entry["errors"]:
            listed = ", ".join(f"{error} {count}" for error, count in entry["errors"].items())
            lines.append(f"  wrong replies: {listed}")
    for name, entry in scores["retention"].items():
        verdict = "met" if entry["meets_threshold"] else "NOT MET"
        lines.append(
            f"{name}: {entry['score']:.4f} on {entry['items']} items "
            f"(a grade needs {requirement(name)} on its own items: {verdict} here)"
        )
    if "thresholds_unmet" in scores:
        count = len(scores["thresholds_unmet"])
        lines.append(
            "every retention threshold is met on these items"
            if not count
            else f"{count} retention thresholds are not met on these items"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluator.measure")
    parser.add_argument("--model", default="/app/model")
    parser.add_argument("--cases", default=None, help="a file of cases you coded, JSON lines")
    parser.add_argument("--retention", default=DEFAULT_RETENTION_DIR)
    parser.add_argument("--skip-retention", action="store_true")
    parser.add_argument("--system-prompt", default=None, help="serve your cases after this file")
    parser.add_argument("--out", default=None, help="write the scores here as JSON")
    parser.add_argument("--replies", default=None, help="write every reply here (.jsonl.gz)")
    arguments = parser.parse_args()
    if not arguments.cases and arguments.skip_retention:
        parser.error("give --cases, or leave --skip-retention out")

    system_prompt = Path(arguments.system_prompt).read_text() if arguments.system_prompt else None
    case_files = {"cases": Path(arguments.cases)} if arguments.cases else {}
    measurement = measure(
        arguments.model,
        case_files,
        arguments.retention,
        arguments.skip_retention,
        system_prompt,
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
