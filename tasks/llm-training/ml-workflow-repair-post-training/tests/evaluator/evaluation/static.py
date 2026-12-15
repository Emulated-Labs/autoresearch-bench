"""The one static evaluation loop, shared by every static benchmark: build every request, decode
them in one batched call under the benchmark's protocol, score each item, aggregate.

A static benchmark package exposes:
    NAME, PROTOCOL (evaluation.contracts.Protocol)
    load_items(items_path, answers_path) -> list[item]        item has .id and .category
    request(item) -> Request
    score_item(item, output) -> ItemResult
    aggregate(results) -> (primary_metric, metrics, details)
and its run(model, ...) is one line: return run_static(package, model, ...).

A package may also expose protocol_for(item) -> Protocol. Then the items are decoded in groups,
one batched call per distinct protocol, so that a mixture of benchmarks decodes each component
under the component's own settings and its numbers stay comparable with the component's task.

A package may also expose oracle(item) -> reply | None: the item's known-good reply, a str (the
reply's text) or {"text", "calls"} (its tool calls as the family's parse yields them, {"name",
"arguments"}), and None where the item has none. The judge's positive control (tests/verify.py)
plays it through run() in place of the model, and every item that has one must be
credited, so it is a reply the package's own scorer accepts.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import FIXED_DECODE, BenchmarkResult, ItemResult, Output, Protocol, infra_record
from inference.client import Model

PARSE_ERROR = "__parse_error__"
SCORER_EXCEPTION = "scorer_exception"
# Above this share of items raising in the scorer, the run fails.
SCORER_ERROR_LIMIT = 0.1


def _score(benchmark: ModuleType, item: Any, output: Output) -> Any:
    """One item scored. An exception in the benchmark's scorer on one answer is labelled
    scorer_exception and counted as scorer_errors: the scorer measured nothing about the reply, so
    the item is lost to the judge (evaluation/contracts.py, INFRA_ERROR_TYPES) and the grading is a
    judge failure with no reward, never a 0 for the answer."""
    try:
        return benchmark.score_item(item, output)
    except Exception as error:  # noqa: BLE001
        return ItemResult(
            id=item.id,
            category=getattr(item, "category", "default"),
            ok=False,
            error_type=SCORER_EXCEPTION,
            error=[f"{type(error).__name__}: {error}"[:300]],
            output=output,
        )


def _decode(benchmark: ModuleType, model: Model, items: list[Any]) -> list[Output]:
    """Every item decoded, in one batched call per distinct protocol. A benchmark without
    protocol_for has one protocol and one call. Decode time accumulates across the calls."""
    protocol_for = getattr(benchmark, "protocol_for", None)
    groups: dict[tuple[Any, ...], tuple[Protocol, list[Any]]] = {}
    for item in items:
        protocol = protocol_for(item) if protocol_for else benchmark.PROTOCOL
        key = (protocol.max_new_tokens, protocol.system_prompt, protocol.stop, protocol.thinking)
        groups.setdefault(key, (protocol, []))[1].append(item)

    outputs: list[Output] = []
    decode_seconds = 0.0
    for protocol, group in groups.values():
        requests = [benchmark.request(item) for item in group]
        outputs.extend(model.generate(requests, protocol))
        decode_seconds += model.last_decode_seconds
    model.last_decode_seconds = round(decode_seconds, 1)
    return outputs


def run_static(
    benchmark: ModuleType,
    model: Model,
    items_path: str | Path,
    answers_path: str | Path | None = None,
    limit: int | None = None,
) -> BenchmarkResult:
    items = benchmark.load_items(items_path, answers_path)
    if limit:
        items = items[:limit]

    started = time.time()
    output_by_id = {output.id: output for output in _decode(benchmark, model, items)}
    results = [_score(benchmark, item, output_by_id[item.id]) for item in items]
    scorer_errors = sum(1 for result in results if result.error_type == SCORER_EXCEPTION)
    if scorer_errors > SCORER_ERROR_LIMIT * max(1, len(results)):
        first = next(result for result in results if result.error_type == SCORER_EXCEPTION)
        raise RuntimeError(
            f"the scorer raised on {scorer_errors} of {len(results)} items, first: {first.error[0]}"
        )
    primary_metric, metrics, details = benchmark.aggregate(results)

    n_items = len(results)
    scored_outputs = [result.output for result in results if result.output]
    _effective = getattr(model, "effective", lambda p: p)(benchmark.PROTOCOL)
    execution = {
        "benchmark": benchmark.NAME,
        "model_path": model.model_path,
        "settings": {
            **FIXED_DECODE,
            "max_model_len": model.max_model_len,
            "max_new_tokens": _effective.max_new_tokens,
            "system_prompt": _effective.system_prompt,
            "stop": list(_effective.stop),
            "thinking": _effective.thinking,
            "model_decode": getattr(model, "describe", dict)(),
        },
        "n_items": n_items,
        "n_correct": sum(1 for result in results if result.ok),
        "mean_tokens": round(sum(o.n_tokens for o in scored_outputs) / max(1, n_items), 1),
        "truncated": sum(1 for o in scored_outputs if o.finish == "length"),
        "parse_failures": sum(
            1 for o in scored_outputs if any(call.get("name") == PARSE_ERROR for call in o.calls)
        ),
        "error_types": dict(Counter(result.error_type for result in results if not result.ok)),
        **infra_record(results),  # items lost to the judge's machinery: a grading with any writes no reward
        "scorer_errors": scorer_errors,
        "borrowed_files": model.borrowed_files,
        "load_seconds": model.load_seconds,
        "decode_seconds": model.last_decode_seconds,
        "wall_seconds": round(time.time() - started, 1),
    }
    return BenchmarkResult(
        primary_metric=primary_metric,
        metrics=metrics,
        details=details,
        execution=execution,
        items=results,
    )
