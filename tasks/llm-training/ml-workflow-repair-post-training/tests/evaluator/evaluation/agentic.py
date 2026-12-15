"""The one agentic evaluation loop, shared by every benchmark whose item is an episode rather than
a single prompt: build one episode per item, advance every episode at once in waves, score each
episode, aggregate.

An agentic benchmark package exposes:
    NAME, PROTOCOL (evaluation.contracts.Protocol)
    load_items(items_path, answers_path) -> list[item]        item has .id and .category
    episode(item) -> episode                                  the object below
    score_item(item, episode) -> ItemResult
    aggregate(results) -> (primary_metric, metrics, details)
and its run(model, ...) is one line: return run_agentic(package, model, ...).

A package may also expose oracle(item) -> list[reply] | None: the replies of an episode known to
succeed, one a turn, each as static.py's oracle takes it; None where the item has none. A package
whose known-good answer is no reply (an item's own solution run in its environment, as Harbor's
oracle agent runs solution/solve.sh) exposes run_oracle(items_path, answers_path, limit) ->
BenchmarkResult instead, an item without one marked error_type "no_oracle". The judge's positive
control (tests/verify.py) grades either, and every item that has one must be credited.

An episode exposes start() -> Request, observe(output) -> Request | None (None when the episode is
finished) and whatever the package's scorer reads off it. The runner never looks inside: it holds
every episode open at once and decodes one wave at a time, so the whole set advances in one
batched model.generate call per step depth rather than one call per episode. That is what makes a
set of several hundred episodes of several turns affordable, and it is why nothing here decodes an
episode on its own.

Determinism is the static runner's: the requests of a wave are decoded in episode order, with
the checkpoint's sampling settings and one seed per request. An episode that returns a request after the package's own cap is stopped by
MAX_EPISODE_DECODES (the package may raise or lower it), which bounds the loop even if a package's
episode never finishes.

Two runner bounds exist because an episode grows its own prompt and a benchmark cannot see the
tokenizer: MAX_EPISODE_DECODES above, and the context bound. A request that does not leave room
for a reply of the benchmark's own length (its protocol's max_new_tokens, as its authors set it)
inside the engine's context ends its episode ("context_cap") and is scored as it stands, rather
than being sent: the pinned engine refuses an over-long prompt by failing the whole batched call,
which would lose the set rather than the item. A request that does leave that room is sent and
decodes under the family's limit, which the engine ends at the end of the context: a family that
reasons first decodes under its whole context (task.toml's model.json floor), and asking that much
room of every turn would end each episode once its conversation passed the context less that floor
(2,048 tokens for Qwen3), a few turns in. So each turn has the room the context still holds, and
every turn that had room under a smaller limit has at least as much under this one.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import FIXED_DECODE, BenchmarkResult, ItemResult, Output, Request, infra_record
from inference.client import Model

DEFAULT_MAX_EPISODE_DECODES = 256


@dataclass
class EpisodeResult(ItemResult):
    """An ItemResult that also carries the episode's decodes, so a saved result can be rescored
    offline: replaying `steps` through the package's own episode reproduces the verdict without a
    GPU."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    episode: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        record["steps"] = self.steps
        record["episode"] = self.episode
        return record


@dataclass
class _Active:
    """One episode in flight: the object itself, its pending request and what it has cost."""

    index: int
    item: Any
    episode: Any
    request: Request | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    n_decodes: int = 0
    n_tokens: int = 0
    n_truncated: int = 0
    reason: str = ""


def _step_record(request: Request, output: Output) -> dict[str, Any]:
    return {
        "id": output.id,
        "request_id": request.id,
        "raw": output.text,
        "calls": [dict(call) for call in output.calls],
        "n_tokens": output.n_tokens,
        "finish": output.finish,
    }


def _fits(model: Model, request: Request, protocol: Any) -> bool:
    """Whether the request leaves room inside the engine's context for a reply of the benchmark's
    own length (the protocol's max_new_tokens before the family's floor raises it, or the
    checkpoint's cap where that is smaller); the reply then decodes into whatever room there is
    (see the module's context bound). Rendering here costs one extra tokenization per step and is
    what keeps one long episode from failing the whole wave. A model that cannot render (a test
    double) is taken at its word."""
    render = getattr(model, "render", None)
    if render is None:
        return True
    effective = getattr(model, "effective", lambda p: p)(protocol)
    room = min(protocol.max_new_tokens, effective.max_new_tokens)
    return len(render(request, effective)) + room <= model.max_model_len


def _advance(active: _Active, output: Output, max_decodes: int) -> None:
    """One episode fed one output: record the step, ask the episode for the next request, and stop
    it at the runner's hard cap so a package whose episode never returns None cannot hang a set."""
    active.steps.append(_step_record(active.request, output))
    active.n_decodes += 1
    active.n_tokens += output.n_tokens
    active.n_truncated += int(output.finish == "length")

    active.request = active.episode.observe(output)
    if active.request is not None and active.n_decodes >= max_decodes:
        active.request = None
        active.reason = "runner_cap"
        return
    if active.request is None:
        active.reason = getattr(active.episode, "finish_reason", "") or "finished"


def run_agentic(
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
    max_decodes = int(getattr(benchmark, "MAX_EPISODE_DECODES", DEFAULT_MAX_EPISODE_DECODES))
    actives = [
        _Active(index=index, item=item, episode=benchmark.episode(item), request=None)
        for index, item in enumerate(items)
    ]
    for active in actives:
        active.request = active.episode.start()
        if active.request is None:
            active.reason = getattr(active.episode, "finish_reason", "") or "finished"

    waves = 0
    decode_seconds = 0.0
    while True:
        wave = []
        for active in actives:
            if active.request is None:
                continue
            if _fits(model, active.request, benchmark.PROTOCOL):
                wave.append(active)
            else:
                active.request = None
                active.reason = "context_cap"
        if not wave:
            break
        requests = [active.request for active in wave]
        outputs = model.generate(requests, benchmark.PROTOCOL)
        decode_seconds += model.last_decode_seconds
        waves += 1
        for active, output in zip(wave, outputs, strict=True):
            _advance(active, output, max_decodes)
    model.last_decode_seconds = round(decode_seconds, 1)

    results: list[ItemResult] = []
    for active in actives:
        verdict = benchmark.score_item(active.item, active.episode)
        results.append(
            EpisodeResult(
                id=verdict.id,
                category=verdict.category,
                ok=verdict.ok,
                error_type=verdict.error_type,
                error=list(verdict.error),
                output=verdict.output,
                steps=active.steps,
                episode={
                    "decodes": active.n_decodes,
                    "tokens": active.n_tokens,
                    "truncated": active.n_truncated,
                    "reason": active.reason,
                },
            )
        )
    primary_metric, metrics, details = benchmark.aggregate(results)

    n_items = len(results)
    n_decodes = sum(active.n_decodes for active in actives)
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
        "waves": waves,
        "decodes": n_decodes,
        "mean_decodes": round(n_decodes / max(1, n_items), 2),
        "mean_tokens": round(sum(active.n_tokens for active in actives) / max(1, n_items), 1),
        "truncated": sum(active.n_truncated for active in actives),
        "episodes_at_cap": sum(
            1 for active in actives if active.reason in ("step_cap", "runner_cap", "context_cap")
        ),
        "end_reasons": dict(Counter(active.reason for active in actives)),
        "error_types": dict(Counter(result.error_type for result in results if not result.ok)),
        **infra_record(results),  # items lost to the judge's machinery: a grading with any writes no reward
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
