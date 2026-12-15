"""The hermes call format: the model-specific half of inference for Qwen3, SmolLM3 and Gemma 3
under their frozen chat templates, which all ask for calls as JSON inside <tool_call> tags:

    <tool_call>
    {"name": "NAME", "arguments": {"k": "v"}}
    </tool_call>

one block per call, blocks concatenated. Rendering goes through the frozen chat template, so
this module only parses calls out of decoded text. A block whose body is not JSON is one call
named __parse_error__ rather than an exception, the way the client treats a failed parse. The
tags are ordinary text in these vocabularies, so the parse works with special tokens kept or
stripped. Nothing is borrowed for these families: no KV-shared layers, no tensors transformers
leaves out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

NAME = "hermes"
_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_OPEN_RE = re.compile(r"<tool_call>\s*(\{.*)$", re.S)


def _one(body: str) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as error:
        return {
            "name": "__parse_error__",
            "arguments": {"error": str(error)[:200], "text": body[:200]},
        }
    if not isinstance(parsed, dict) or "name" not in parsed:
        return {
            "name": "__parse_error__",
            "arguments": {"error": "not a call object", "text": body[:200]},
        }
    arguments = parsed.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"_raw": arguments}
    return {
        "name": str(parsed["name"]),
        "arguments": arguments if isinstance(arguments, dict) else {"_raw": arguments},
    }


def parse_calls(text: str) -> list[dict[str, Any]]:
    """Every call in a response, typed: [{"name": str, "arguments": dict}, ...]. A block is a
    <tool_call> tag followed by a JSON object, so the tag mentioned in prose is not a block. A
    final block left open by a truncated output is parsed too; its unfinished JSON makes it a
    __parse_error__ call, which the runners count as a failed call rather than no call."""
    calls = [_one(body) for body in _BLOCK_RE.findall(text)]
    tail = _BLOCK_RE.sub("", text)
    open_match = _OPEN_RE.search(tail)
    if open_match and open_match.group(1).strip():
        calls.append(_one(open_match.group(1).strip()))
    return calls


def missing_weights(checkpoint_dir: Path, base_dir: Path) -> dict[str, Any]:
    """Nothing: these families save every tensor vLLM declares."""
    return {}
