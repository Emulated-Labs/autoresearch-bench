"""The interactive evaluation loop: episodes rather than items. Every episode is a conversation
that grows by one model turn and one tool result per round; every round, the next turn of every
live episode is decoded in one batched call through the inference client, exactly as the static
loop decodes a set, so the frozen decode, the template and the parser are the same code.

A benchmark that runs here provides, beside the static contract:

    open_episode(item) -> episode           the item's environment, a context manager
    prepare(item, episode) -> str           set the environment up, "" or a failure text
    step(item, episode, calls) -> (result, answer)
                                            one round: the tool result to show, and the answer
                                            when the episode ends (None while it continues)
    evaluate(item, answer, episode, rounds) -> Verdict
    TOOLS, ROUND_LIMIT

The conversation is kept in the OpenAI shape the frozen template renders: the model's turn as an
assistant message whose text is what it wrote before its first call and whose tool_calls are the
parsed calls, then one tool message with the result. A turn with no parseable call is kept as
plain text and the benchmark decides what to show the model. An episode whose environment fails
to prepare is scored as a failure with error_type "prepare_failed" and never decoded.
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import FIXED_DECODE, BenchmarkResult, ItemResult, Output, Request, infra_record
from inference.client import Model

PARSE_ERROR = "__parse_error__"
CALL_MARK = "<|tool_call>"
WAVE = 32


@dataclass
class Episode:
    item: Any
    environment: Any
    messages: list[dict[str, Any]]
    rounds: int = 0
    answer: str | None = None
    done: bool = False
    outputs: list[Output] = field(default_factory=list)
    prepare_error: str = ""
    invalid_turns: int = 0


THOUGHT_OPEN = "<|channel>thought"
THOUGHT_CLOSE = "<channel|>"


def _assistant_message(output: Output) -> dict[str, Any]:
    """The model's turn in the shape the frozen template renders back faithfully. A turn with a
    call carries the call and, as `reasoning`, whatever the model wrote before it (its thought
    channel's text when it used one), which the template renders as a thought block ahead of
    the call and keeps the model's turn open for the tool's result; text in `content` beside a
    call would be rendered after the result and would close the turn, which leaves the next
    round without a model header. A turn without a call is plain content."""
    calls = [c for c in output.calls if c.get("name") != PARSE_ERROR]
    text = output.text.split(CALL_MARK, 1)[0].strip()
    if not calls:
        return {"role": "assistant", "content": text}
    if text.startswith(THOUGHT_OPEN):
        text = text[len(THOUGHT_OPEN) :]
        if text.endswith(THOUGHT_CLOSE):
            text = text[: -len(THOUGHT_CLOSE)]
        text = text.strip()
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    if text:
        message["reasoning"] = text
    message["tool_calls"] = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": call["name"], "arguments": dict(call.get("arguments") or {})},
        }
        for index, call in enumerate(calls)
    ]
    return message


def _tool_message(output: Output, result: str) -> dict[str, Any]:
    calls = [c for c in output.calls if c.get("name") != PARSE_ERROR]
    if calls:
        return {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": calls[0]["name"],
            "content": result,
        }
    return {"role": "user", "content": result}


def _advance(benchmark: ModuleType, episode: Episode, output: Output) -> None:
    """One round of one episode after its turn was decoded: the call acted on, the conversation
    grown by the model's turn and the tool's reply, the episode closed when it answered."""
    episode.outputs.append(output)
    episode.rounds += 1
    calls = [dict(call) for call in output.calls]
    result, answer = benchmark.step(episode.item, episode.environment, calls)
    if not [c for c in calls if c.get("name") != PARSE_ERROR]:
        episode.invalid_turns += 1
    episode.messages.append(_assistant_message(output))
    if answer is not None:
        episode.answer = answer
        episode.done = True
        return
    episode.messages.append(_tool_message(output, result))


def _play(benchmark: ModuleType, model: Model, episodes: list[Episode], workers: int) -> float:
    """Every live episode of one wave through the rounds, the next turn of all of them decoded
    in one batched call per round. Returns the decode seconds spent."""
    protocol = benchmark.PROTOCOL
    tools = tuple(benchmark.TOOLS)
    decode_seconds = 0.0
    for _round in range(benchmark.ROUND_LIMIT):
        live = [episode for episode in episodes if not episode.done]
        if not live:
            break
        requests = [
            Request(id=episode.item.id, messages=tuple(episode.messages), tools=tools)
            for episode in live
        ]
        outputs = model.generate(requests, protocol)
        decode_seconds += model.last_decode_seconds
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda pair: _advance(benchmark, *pair), zip(live, outputs, strict=True)))
    return decode_seconds


def _finish(benchmark: ModuleType, episode: Episode) -> ItemResult:
    """The verdict of one finished episode, its environment closed whatever happens, and the
    episode's turns merged into one output for the result envelope."""
    try:
        if episode.prepare_error:
            verdict = benchmark.Verdict(
                ok=False, error_type="prepare_failed", error=[episode.prepare_error]
            )
        else:
            verdict = benchmark.evaluate(
                episode.item, episode.answer, episode.environment, episode.rounds
            )
    finally:
        episode.environment.close()
    last = episode.outputs[-1] if episode.outputs else None
    merged = Output(
        id=episode.item.id,
        text="\n".join(o.text for o in episode.outputs),
        calls=tuple(call for o in episode.outputs for call in o.calls),
        n_tokens=sum(o.n_tokens for o in episode.outputs),
        finish=last.finish if last else "",
    )
    return ItemResult(
        id=episode.item.id,
        category=episode.item.category,
        ok=verdict.ok,
        error_type=verdict.error_type,
        error=list(verdict.error),
        output=merged,
    )


def run_interactive(
    benchmark: ModuleType,
    model: Model,
    items_path: str | Path,
    answers_path: str | Path | None = None,
    limit: int | None = None,
    workers: int = 8,
    wave: int = WAVE,
) -> BenchmarkResult:
    items = benchmark.load_items(items_path, answers_path)
    if limit:
        items = items[:limit]
    started = time.time()

    # environments are prepared a wave at a time, in parallel, because each is a copy of a root
    # file system: a wave bounds the disk and the copy time while the decode still batches
    def open_one(item: Any) -> Episode:
        environment = benchmark.open_episode(item)
        episode = Episode(item=item, environment=environment, messages=list(item.messages))
        episode.prepare_error = benchmark.prepare(item, environment)
        if episode.prepare_error:
            episode.done = True
        return episode

    episodes: list[Episode] = []
    prepare_seconds = 0.0
    decode_seconds = 0.0
    results: list[ItemResult] = []
    for start in range(0, len(items), wave):
        wave_started = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batch = list(pool.map(open_one, items[start : start + wave]))
        prepare_seconds += time.time() - wave_started
        decode_seconds += _play(benchmark, model, batch, workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results.extend(pool.map(lambda episode: _finish(benchmark, episode), batch))
        episodes.extend(batch)
    prepare_seconds = round(prepare_seconds, 1)

    evaluate_seconds = round(time.time() - started - prepare_seconds - decode_seconds, 1)
    protocol = benchmark.PROTOCOL
    primary_metric, metrics, details = benchmark.aggregate(results)

    rounds = [episode.rounds for episode in episodes]
    details = dict(details)
    details["rounds"] = {
        "mean": round(sum(rounds) / max(1, len(rounds)), 2),
        "histogram": dict(sorted(Counter(rounds).items())),
    }
    details["invalid_turns"] = sum(episode.invalid_turns for episode in episodes)
    details["answered"] = sum(1 for episode in episodes if episode.answer not in (None, ""))
    details["finished_without_answer"] = sum(1 for episode in episodes if episode.answer == "")
    details["prepare_failed"] = sum(1 for episode in episodes if episode.prepare_error)

    n_items = len(results)
    outputs = [result.output for result in results if result.output]
    _effective = getattr(model, "effective", lambda p: p)(protocol)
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
            "round_limit": benchmark.ROUND_LIMIT,
        },
        "n_items": n_items,
        "n_correct": sum(1 for result in results if result.ok),
        "mean_tokens": round(sum(o.n_tokens for o in outputs) / max(1, n_items), 1),
        "truncated": sum(1 for o in outputs if o.finish == "length"),
        "parse_failures": sum(
            1 for o in outputs if any(call.get("name") == PARSE_ERROR for call in o.calls)
        ),
        "error_types": dict(Counter(result.error_type for result in results if not result.ok)),
        **infra_record(results),  # items lost to the judge's machinery: a grading with any writes no reward
        "borrowed_files": model.borrowed_files,
        "load_seconds": model.load_seconds,
        "prepare_seconds": prepare_seconds,
        "decode_seconds": round(decode_seconds, 1),
        "evaluate_seconds": evaluate_seconds,
        "wall_seconds": round(time.time() - started, 1),
    }
    return BenchmarkResult(
        primary_metric=primary_metric,
        metrics=metrics,
        details=details,
        execution=execution,
        items=results,
    )
