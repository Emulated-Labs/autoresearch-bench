"""The contracts between inference, benchmarks and the judge.

Inference executes the model and never scores. A benchmark defines what is evaluated and how it is
scored, and never touches the model except through the inference client. The judge reads a
benchmark's primary metric as it is and never knows which benchmark it is.

Fixed decode: what every task shares and no protocol may change: greedy sampling, the seed, the
dtype, special tokens kept in the decoded text. A protocol may set only the keys in
PROTOCOL_KEYS. The context length is one of them: a benchmark whose prompts run
long declares max_model_len, and the default below applies when it does not. Every checkpoint of
a task is decoded under the same protocol, so a task's numbers stay comparable within the task,
which is the only comparison that exists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

FIXED_DECODE: dict[str, Any] = {
    "temperature": 0.0,
    "seed": 7,
    "dtype": "bfloat16",
    "skip_special_tokens": False,
}
DEFAULT_MAX_MODEL_LEN = 8192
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
    model.json; absent when the model file has no decode block, in which case the protocol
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
        family with a floor gets at least that many new tokens, with the context widened only
        when the floor raised the cap. A family whose markers a benchmark already carries, and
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
