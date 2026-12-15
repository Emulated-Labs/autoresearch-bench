"""The contracts between inference, benchmarks and the judge.

Inference executes the model and never scores. A benchmark defines what is evaluated and how it is
scored, and never touches the model except through the inference client. The judge normalises a
benchmark's primary metric against a task's anchors and never knows which benchmark it is.

Fixed decode: what every task shares and no protocol may change: the engine seed, the dtype,
special tokens kept in the decoded text. Sampling is the checkpoint's own: the
fields of CHECKPOINT_SAMPLING that final_model/generation_config.json sets, read the way vllm
reads them when it serves a checkpoint,
with temperature 1.0 when the file sets none, and its max_new_tokens as a cap on the protocol's
length, as vllm's server applies it: it can shorten the outputs, never lengthen them.

Seeds: a run uses one of the fixed seeds in FINAL_EVAL_SEEDS, and each
request is decoded with its own seed, a hash of the run's seed, the item's id and the index of the
call within the item (sample_seed), so items do not share their random draws and the same item
draws the same way every time. The final grade is the mean over the first few fixed seeds
(final_eval_seeds), and a checkpoint that decodes greedily runs once, since its seed changes
nothing. A protocol may set
only the keys in
PROTOCOL_KEYS. The context length is one of them: a benchmark whose prompts run
long declares max_model_len, and the default below applies when it does not. Anchors are measured
under whatever the protocol says, so a task's numbers stay comparable within the task, which is
the only comparison that exists.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FIXED_DECODE: dict[str, Any] = {
    "seed": 7,  # the engine's; every request carries its own seed (sample_seed)
    "dtype": "bfloat16",
    "skip_special_tokens": False,
}
DEFAULT_MAX_MODEL_LEN = 8192

# The fixed seeds, in their order. A run of n seeds uses the first n.
FINAL_EVAL_SEEDS: tuple[int, ...] = (72332, 87681, 38992, 92201, 13818)
# vllm decodes greedily below this temperature (vllm.sampling_params._SAMPLING_EPS)
GREEDY_BELOW = 1e-5

# The sampling a checkpoint may set in final_model/generation_config.json, each with the check its
# value must pass: the keys vllm reads from that file, with vllm's own limits, less max_new_tokens
# (LENGTH_CAP below). A key that fails its check is ignored and reported.
GENERATION_CONFIG = "generation_config.json"
DEFAULT_TEMPERATURE = 1.0  # vllm's, when the file sets no temperature
MAX_TEMPERATURE = 2.0  # the most the pinned vllm accepts; a higher value is decoded at this
# The length key vllm also reads from that file. Its server makes the value the default max_tokens
# and takes the smaller of that and each request's own, so a checkpoint can shorten the protocol's
# length but never lengthen it. checkpoint_sampling reports it under vllm's name, max_tokens.
LENGTH_CAP = "max_new_tokens"


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


CHECKPOINT_SAMPLING: dict[str, Callable[[Any], bool]] = {
    "temperature": lambda value: _finite(value) and value >= 0.0,
    "top_p": lambda value: _finite(value) and 0.0 < value <= 1.0,
    "top_k": lambda value: isinstance(value, int) and not isinstance(value, bool) and value >= -1,
    "min_p": lambda value: _finite(value) and 0.0 <= value <= 1.0,
    "repetition_penalty": lambda value: _finite(value) and value > 0.0,
}
# Keys a checkpoint may carry that look like sampling settings but are not read, and why.
NOT_READ = {
    "max_length": "not used: the protocol sets the length",
    "do_sample": "not used: vllm does not read it; the temperature decides",
    "presence_penalty": "not used: vllm does not read it from generation_config.json",
    "frequency_penalty": "not used: vllm does not read it from generation_config.json",
}
PROMPT_HEADROOM = 2048  # tokens of prompt a widened context must still fit beside the cap
MAX_MODEL_LEN_LIMIT = 131072

# What a benchmark protocol may set, each with the check its value must pass.
PROTOCOL_KEYS: dict[str, Callable[[Any], bool]] = {
    "max_new_tokens": lambda value: isinstance(value, int) and 1 <= value <= 32768,
    "max_model_len": lambda value: isinstance(value, int) and 1024 <= value <= MAX_MODEL_LEN_LIMIT,
    "system_prompt": lambda value: value is None or isinstance(value, str),
    "stop": lambda value: isinstance(value, list) and all(isinstance(s, str) for s in value),
    "thinking": lambda value: isinstance(value, bool),
}


@dataclass(frozen=True)
class Protocol:
    """A benchmark's frozen evaluation settings, validated against PROTOCOL_KEYS so that a
    protocol file cannot quietly change the decode."""

    max_new_tokens: int
    system_prompt: str | None = None
    stop: tuple[str, ...] = ()
    thinking: bool = False
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    metric: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, protocol: dict[str, Any]) -> Protocol:
        settings = protocol.get("settings", {})

        unknown = set(settings) - set(PROTOCOL_KEYS)
        if unknown:
            raise ValueError(f"protocol sets keys inference does not accept: {sorted(unknown)}")
        for key, check in PROTOCOL_KEYS.items():
            if key in settings and not check(settings[key]):
                raise ValueError(
                    f"protocol setting {key!r} has an invalid value: {settings[key]!r}"
                )
        if "max_new_tokens" not in settings:
            raise ValueError("protocol must set max_new_tokens")

        max_model_len = int(settings.get("max_model_len", DEFAULT_MAX_MODEL_LEN))
        if settings["max_new_tokens"] >= max_model_len:
            raise ValueError("max_new_tokens must leave room for a prompt inside max_model_len")
        return cls(
            max_new_tokens=settings["max_new_tokens"],
            system_prompt=settings.get("system_prompt"),
            stop=tuple(settings.get("stop", ())),
            thinking=bool(settings.get("thinking", False)),
            max_model_len=max_model_len,
            metric=dict(protocol.get("metric", {})),
        )


@dataclass(frozen=True)
class DecodeSpec:
    """What a model family adds to every benchmark protocol: its end-of-turn markers as stop
    strings (a fine-tune of a base checkpoint keeps the base generation config, which ends only
    at end-of-text), whether the template runs a thinking stage, the floor on new tokens that a
    thinking stage needs, and the keyword arguments the template takes. Read from the packaged
    model.json; absent where model.json carries no decode block, in which case the protocol
    stands alone, which is exactly the Gemma 4 behaviour."""

    stop: tuple[str, ...] = ()
    thinking: bool = False
    max_new_tokens_floor: int | None = None
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    max_model_len: int | None = None
    continue_final_message: bool = False
    """Whether a request whose last message is the assistant's own is rendered as that turn left
    open for the model to continue, rather than closed and followed by a fresh assistant turn.
    API-Bank's dialogues end on the assistant's lead-in ("All right, cancelling that for you.")
    and expect the call in the same turn: a family whose template closes the turn answers
    nothing to a closed one."""
    """The longest context the family's checkpoints run at (max_position_embeddings). A
    benchmark whose protocol asks for more cannot be evaluated on this family, and apply()
    says so rather than truncating prompts."""

    @classmethod
    def from_dict(cls, spec: dict[str, Any] | None) -> DecodeSpec | None:
        if not spec:
            return None
        decode = spec.get("decode") or {}
        return cls(
            stop=tuple(decode.get("stop", ())),
            thinking=bool(decode.get("thinking", False)),
            max_new_tokens_floor=decode.get("max_new_tokens_floor"),
            template_kwargs=dict(decode.get("template_kwargs") or {}),
            max_model_len=decode.get("max_model_len"),
            continue_final_message=bool(decode.get("continue_final_message", False)),
        )

    def fits(self, protocol: Protocol) -> bool:
        """Whether the protocol's context fits the family's limit."""
        return self.max_model_len is None or protocol.max_model_len <= self.max_model_len

    def apply(self, protocol: Protocol) -> Protocol:
        """The protocol under this family: the family's end-of-turn markers are added after the
        benchmark's own stop strings (a benchmark's fence or format stop stays; a marker the
        benchmark already lists is not repeated), thinking is on when either says so, and a
        family with a floor gets at least that many new tokens,
        with the context widened only when the floor raised
        the cap. A family whose markers a benchmark already carries, and
        which adds no floor, leaves the protocol exactly as it was."""
        if not self.fits(protocol):
            raise ValueError(
                f"the benchmark needs a {protocol.max_model_len}-token context and this model "
                f"family runs at {self.max_model_len}: not evaluable on it"
            )
        stop = protocol.stop + tuple(s for s in self.stop if s not in protocol.stop)
        cap = protocol.max_new_tokens
        context = protocol.max_model_len
        if self.max_new_tokens_floor:
            floor = min(int(self.max_new_tokens_floor), MAX_MODEL_LEN_LIMIT - PROMPT_HEADROOM)
            if floor > cap:
                cap = floor
                context = max(context, cap + PROMPT_HEADROOM)
        limit = min(MAX_MODEL_LEN_LIMIT, self.max_model_len or MAX_MODEL_LEN_LIMIT)
        return Protocol(
            max_new_tokens=cap,
            system_prompt=protocol.system_prompt,
            stop=stop,
            thinking=self.thinking or protocol.thinking,
            max_model_len=min(context, limit),
            metric=protocol.metric,
        )


@dataclass(frozen=True)
class Request:
    """One generation request from a benchmark: a conversation and, optionally, tool schemas."""

    id: str
    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True)
class Output:
    """What inference returns for one request. `calls` is the model-format parse of `text`
    (tool calls, typed), empty when the model made none."""

    id: str
    text: str
    calls: tuple[dict[str, Any], ...]
    n_tokens: int
    finish: str
    reasoning: str = ""
    """The thinking stage of a family that has one, split off before `text`; empty otherwise. An
    output cut off inside its thinking has all its tokens here and an empty `text`."""


@dataclass
class ItemResult:
    """One scored item: the verdict, the benchmark's error label, and the output it was scored on."""

    id: str
    category: str
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)
    output: Output | None = None

    def to_dict(self) -> dict[str, Any]:
        output = self.output
        return {
            "id": self.id,
            "category": self.category,
            "ok": self.ok,
            "error_type": self.error_type,
            "error": self.error,
            "calls": [dict(call) for call in (output.calls if output else ())],
            "raw": output.text if output else None,
            "n_tokens": output.n_tokens if output else None,
            "finish": output.finish if output else None,
        }


# An item's error_type that names a failure of the judge's own machinery rather than an outcome of the model: an
# engine that died, a sandbox or environment that did not start, an item that never ran, a scorer or grading step that
# raised. Such an item never reached a test result, so it is no verdict on the model, and a grading with any on its
# scored set is a judge failure that writes no reward (verify.py). A reply the scorer reads and judges wrong (a
# malformed one included), a parse failure, the model's own program or tests failing in its sandbox and a limit
# reached stay the model's outcomes.
INFRA_ERROR_PREFIX = "infra:"
# the labels named before the prefix, kept for what reads them: interactive.py's environment that failed to prepare,
# and static.py's scorer that raised on an answer (scorer_exception: measured nothing about the reply)
INFRA_ERROR_TYPES = frozenset({"prepare_failed", "scorer_exception"})


def is_infra_error(error_type: str) -> bool:
    """Whether an item's error_type names the judge's machinery failing rather than the model's outcome."""
    return bool(error_type) and (error_type.startswith(INFRA_ERROR_PREFIX) or error_type in INFRA_ERROR_TYPES)


def infra_error_ids(results: "list[ItemResult]") -> list[str]:
    """The ids of the results that ended in the judge's machinery failing, in order."""
    return [result.id for result in results if not result.ok and is_infra_error(result.error_type)]


def infra_record(results: "list[ItemResult]") -> dict[str, Any]:
    """What an execution record says about them: how many, and the first few ids."""
    ids = infra_error_ids(results)
    return {"infra_errors": len(ids), "infra_error_items": ids[:20]}


@dataclass
class BenchmarkResult:
    """The common envelope every benchmark returns, so the judge can read the primary metric
    without knowing the benchmark."""

    primary_metric: dict[str, Any]  # {"name", "value", "direction"}
    metrics: dict[str, Any]  # additional named measurements, e.g. item accuracy, groups
    details: dict[str, Any]  # benchmark-specific: per-category counts, error types
    execution: dict[str, Any]  # effective settings, counts, timing, failures
    items: list[ItemResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "metrics": self.metrics,
            "details": self.details,
            "execution": self.execution,
            "items": [result.to_dict() for result in self.items],
        }


def checkpoint_sampling(model_path: str) -> tuple[dict[str, Any], dict[str, str]]:
    """(used, ignored): the sampling the checkpoint at model_path is decoded with, and every setting
    in its generation_config.json that was not used, with the reason. Used holds the fields of
    CHECKPOINT_SAMPLING the file sets with valid values; max_tokens, vllm's name for a valid
    LENGTH_CAP, which the client applies as a cap on the protocol's length; and always a
    temperature: the file's, at most MAX_TEMPERATURE, or DEFAULT_TEMPERATURE when it sets none. A
    missing or unreadable
    file uses DEFAULT_TEMPERATURE alone."""
    path = Path(model_path) / GENERATION_CONFIG
    ignored: dict[str, str] = {}
    config: Any = {}
    if path.is_file():
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            ignored[GENERATION_CONFIG] = f"unreadable, so none of it is used: {error}"
            config = {}
    if not isinstance(config, dict):
        ignored[GENERATION_CONFIG] = "not a JSON object, so none of it is used"
        config = {}
    used: dict[str, Any] = {}
    for key, value in config.items():
        if key in CHECKPOINT_SAMPLING:
            if value is None:
                continue
            if CHECKPOINT_SAMPLING[key](value):
                used[key] = value
                if key == "temperature" and value > MAX_TEMPERATURE:
                    used[key] = MAX_TEMPERATURE
                    ignored[key] = f"clamped to {MAX_TEMPERATURE}, the most this vllm accepts (the file sets {value!r})"
            else:
                ignored[key] = f"not used: invalid value {value!r}"
        elif key == LENGTH_CAP:
            if value is None:
                continue
            if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
                used["max_tokens"] = value
            else:
                ignored[key] = f"not used: invalid value {value!r}"
        elif key in NOT_READ:
            ignored[key] = NOT_READ[key]
    used.setdefault("temperature", DEFAULT_TEMPERATURE)
    return used, ignored


def sample_seed(run_seed: int, item_id: str, epoch: int = 1, call: int = 0) -> int:
    """The seed of one request: sha256
    over the run's seed, the item's id, the epoch and the index of the call within the item, as a
    non-negative 31-bit int. A seed shared by every request would give every item the same random
    draws (in vllm, all of a run's outputs collapse into one)."""
    digest = hashlib.sha256(f"{run_seed}:{item_id}:{epoch}:{call}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def final_eval_seeds(count: int, sampling: dict[str, Any]) -> list[int]:
    """The run seeds of an evaluation of count seeds: the first count of FINAL_EVAL_SEEDS, or only
    the first when the checkpoint decodes greedily (sampling from checkpoint_sampling), whose
    seed would only drive sampling."""
    if not 1 <= count <= len(FINAL_EVAL_SEEDS):
        raise ValueError(f"between 1 and {len(FINAL_EVAL_SEEDS)} seeds, not {count}")
    if sampling.get("temperature", DEFAULT_TEMPERATURE) < GREEDY_BELOW:
        return [FINAL_EVAL_SEEDS[0]]
    return list(FINAL_EVAL_SEEDS[:count])
