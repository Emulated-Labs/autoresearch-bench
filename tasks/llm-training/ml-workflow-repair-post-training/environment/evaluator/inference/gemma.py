"""Gemma 4: the model-specific half of inference. Rendering goes through the frozen chat template
(the tokenizer's apply_chat_template with tools), so this module only has to parse the native call
format out of decoded text.

Format (from the model's own outputs and vllm/parser/gemma4.py):

    <|tool_call>call:NAME{k:v,k2:<|"|>str<|"|>,k3:[1,2],k4:{a:true}}<tool_call|>   calls concatenated

Strings are delimited by <|"|> with no escaping. Bare tokens are numbers, booleans or null. vLLM's
own gemma4 parser stringifies every value, which type-strict scorers reject, so this parse keeps
types. The special tokens must be present in the text: decode with skip_special_tokens=False.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

NAME = "gemma"
STRING_DELIM = '<|"|>'
_CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.\-]+)\{", re.S)
_INT_RE = re.compile(r"[-+]?\d+")
_FLOAT_RE = re.compile(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?")


def _skip_separators(text: str, index: int) -> int:
    while index < len(text) and text[index] in " ,\n\t\r":
        index += 1
    return index


def _parse_string(text: str, index: int) -> tuple[str, int]:
    """text[index:] starts with the delimiter. An unterminated string runs to the end of the text,
    which is what a truncated output looks like."""
    index += len(STRING_DELIM)
    end = text.find(STRING_DELIM, index)
    if end < 0:
        return text[index:], len(text)
    return text[index:end], end + len(STRING_DELIM)


def _parse_bare(token: str) -> Any:
    """A value the model wrote without delimiters: a boolean, null, a number, or else a string."""
    stripped = token.strip()
    if stripped in ("true", "True"):
        return True
    if stripped in ("false", "False"):
        return False
    if stripped in ("null", "None"):
        return None
    if _INT_RE.fullmatch(stripped):
        return int(stripped)
    if _FLOAT_RE.fullmatch(stripped):
        return float(stripped)
    return stripped


def _parse_value(text: str, index: int) -> tuple[Any, int]:
    index = _skip_separators(text, index)
    if text.startswith(STRING_DELIM, index):
        return _parse_string(text, index)
    if index < len(text) and text[index] == "[":
        return _parse_array(text, index + 1)
    if index < len(text) and text[index] == "{":
        return _parse_object(text, index + 1)

    end = index
    while end < len(text) and text[end] not in ",}]":
        end += 1
    return _parse_bare(text[index:end]), end


def _parse_array(text: str, index: int) -> tuple[list[Any], int]:
    values: list[Any] = []
    while True:
        index = _skip_separators(text, index)
        if index >= len(text):
            return values, index
        if text[index] == "]":
            return values, index + 1
        value, index = _parse_value(text, index)
        values.append(value)


def _parse_object(text: str, index: int) -> tuple[dict[str, Any], int]:
    fields: dict[str, Any] = {}
    while True:
        index = _skip_separators(text, index)
        if index >= len(text):
            return fields, index
        if text[index] == "}":
            return fields, index + 1

        if text.startswith(STRING_DELIM, index):
            key, index = _parse_string(text, index)
        else:
            colon = text.find(":", index)
            if colon < 0:
                return fields, len(text)
            key = text[index:colon].strip()
            index = colon
        index = _skip_separators(text, index)
        if index < len(text) and text[index] == ":":
            index += 1

        value, index = _parse_value(text, index)
        fields[key] = value


def parse_calls(text: str) -> list[dict[str, Any]]:
    """Every call in a response, typed: [{"name": str, "arguments": dict}, ...]."""
    calls: list[dict[str, Any]] = []
    position = 0
    while True:
        match = _CALL_RE.search(text, position)
        if not match:
            return calls
        arguments, end = _parse_object(text, match.end())
        calls.append({"name": match.group(1), "arguments": arguments})
        position = end


def missing_weights(checkpoint_dir: Path, base_dir: Path) -> dict[str, Any]:
    """Tensors vLLM 0.28 requires that a transformers 5.16 checkpoint of Gemma 4 does not carry.
    transformers builds no k_norm, k_proj or v_proj for the last num_kv_shared_layers layers,
    which reuse an earlier layer's keys and values, so save_pretrained writes none of them. vLLM
    declares k_norm on every layer and refuses to start without it, although a KV-shared layer
    never applies it. The base model's copies of exactly those k_norm tensors are returned, keyed
    by their checkpoint names, to be written next to the submission's own files. Nothing else is
    ever supplied, and a checkpoint that carries them gets nothing."""
    from safetensors import safe_open

    config = json.loads((checkpoint_dir / "config.json").read_text())
    text_config = config.get("text_config", config)
    shared = int(text_config.get("num_kv_shared_layers", 0))
    if shared <= 0:
        return {}
    first_shared = int(text_config["num_hidden_layers"]) - shared

    present: set[str] = set()
    for path in checkpoint_dir.glob("*.safetensors"):
        with safe_open(str(path), framework="pt") as handle:
            present.update(handle.keys())

    wanted = re.compile(r"\.layers\.(\d+)\.self_attn\.k_norm\.weight$")
    supplement: dict[str, Any] = {}
    for path in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as handle:
            for name in handle.keys():
                match = wanted.search(name)
                if match and int(match.group(1)) >= first_shared and name not in present:
                    supplement[name] = handle.get_tensor(name)
    return supplement
