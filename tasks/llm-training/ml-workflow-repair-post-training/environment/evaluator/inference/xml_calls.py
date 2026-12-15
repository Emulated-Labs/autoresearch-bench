"""The XML call format: the model-specific half of inference for Qwen3.5 and Granite 4.1/4.2 under
their chat templates, which both ask for calls as:

    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

one block per call, blocks concatenated. Rendering goes through the frozen chat template, so this
module only parses calls out of decoded text, by the rules of vLLM 0.28.0's own parser for this
format (vllm/parser/qwen3.py, the qwen3_coder and qwen3_xml tool parsers):

- a parameter runs to its </parameter>, or to the next <parameter= when that is missing; a last
  parameter left open is dropped; one newline is trimmed from each end of its value;
- a call is whole at its </function>, and another may follow it in the same block (no
  </tool_call> between them);
- each value is typed from the request's tool schema (the parameter's JSON Schema type: null,
  integer, number, boolean, object or array, else the string; an object or array as its JSON
  says, members included), and a parameter the schema does not name, or a call to a tool the
  request does not offer, keeps its strings.

Where this departs from vLLM, so that the format mentioned in prose is never a call: a call must
open with <tool_call> and then <function= (vLLM also takes a bare <function=). A final block left
open before its </function> by a truncated output is one call named __parse_error__, the way the
client treats a failed parse (inference/hermes.py does the same with unfinished JSON). The tags are
ordinary text in these vocabularies (<tool_call> is an added token that is not special), so the
parse works with special tokens kept or stripped. Nothing is borrowed for these families.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

NAME = "xml"
SCHEMA_TYPED = True  # parse_calls takes the request's tools (inference/client.py passes them)
PARSE_ERROR = "__parse_error__"

_OPEN_RE = re.compile(r"<tool_call>\s*<function=")
_NEXT_RE = re.compile(r"\s*<function=")  # another call in the same block, after a </function>
_NAME_END_RE = re.compile(r">|</function>")
# vLLM 0.28.0's _PARAM_RE: a parameter closed by </parameter> or by the next <parameter=
_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>]*)>(.*?)(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))", re.S
)
_TYPE_ALIASES = {
    "str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
    "int": "integer", "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer",
    "uint64": "integer", "long": "integer", "short": "integer", "unsigned": "integer",
    "float": "number", "float32": "number", "float64": "number", "double": "number",
    "bool": "boolean", "dict": "object", "arr": "array", "list": "array", "sequence": "array",
}
_PRIORITY = ("null", "integer", "number", "boolean", "object", "array", "string")


def _trim(value: str) -> str:
    """One leading and one trailing newline off, the template's markup around a value."""
    value = value[1:] if value.startswith("\n") else value
    return value[:-1] if value.endswith("\n") else value


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    return True


def schema_types(schema: Any) -> list[str]:
    """Every type a JSON Schema allows (type, enum values, anyOf/oneOf/allOf), ["string"] when it
    says none: vLLM's extract_types_from_schema."""
    if not isinstance(schema, dict):
        return ["string"]
    types: set[str] = set()
    given = schema.get("type")
    if isinstance(given, str):
        types.add(given)
    elif isinstance(given, list):
        types.update(t for t in given if isinstance(t, str))
    enum = schema.get("enum")
    for value in enum if isinstance(enum, list) else []:
        types.add("null" if value is None else "boolean" if isinstance(value, bool) else
                  "integer" if isinstance(value, int) else "number" if isinstance(value, float) else
                  "string" if isinstance(value, str) else "array" if isinstance(value, list) else
                  "object" if isinstance(value, dict) else "string")
    for choice in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(choice), list):
            for option in schema[choice]:
                types.update(schema_types(option))
    return sorted(types) if types else ["string"]


def typed(value: str, types: list[str]) -> Any:
    """A raw value as the first of its schema's types it reads as (null, integer, number, boolean,
    object, array, string, in that order), else JSON, else the string: vLLM's coerce_to_schema_type."""
    wanted = {_TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in types}
    for kind in _PRIORITY:
        if kind not in wanted:
            continue
        if kind == "null":
            if value.lower() == "null":
                return None
        elif kind == "string":
            return value
        elif kind == "integer":
            try:
                return int(value)
            except ValueError:
                pass
        elif kind == "number":
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                return number if number != int(number) else int(number)
        elif kind == "boolean":
            word = value.lower().strip()
            if word in ("true", "1"):
                return True
            if word in ("false", "0"):
                return False
        else:  # object, array
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if _finite(parsed):
                return parsed
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    return parsed if _finite(parsed) else value


def _properties(tools: Any) -> dict[str, dict]:
    """Each offered tool's parameter schemas by name, from OpenAI-style tools ({"type": "function",
    "function": {...}}) or bare ones ({"name", "parameters"})."""
    found: dict[str, dict] = {}
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
        properties = parameters.get("properties")
        if isinstance(function.get("name"), str):
            found[function["name"]] = properties if isinstance(properties, dict) else {}
    return found


def _call(name: str, body: str, schemas: dict[str, dict]) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for match in _PARAM_RE.finditer(body):
        arguments[match.group(1)] = _trim(match.group(2))
    properties = schemas.get(name, {})
    return {
        "name": name,
        "arguments": {k: typed(v, schema_types(properties[k])) if isinstance(properties.get(k), dict) else v
                      for k, v in arguments.items()},
    }


def _open(text: str) -> dict[str, Any]:
    return {"name": PARSE_ERROR, "arguments": {"error": "a call left open", "text": text[:200]}}


def parse_calls(text: str, tools: Any = None) -> list[dict[str, Any]]:
    """Every call in a response, typed: [{"name": str, "arguments": dict}, ...]. A call opens with
    <tool_call> and then <function=NAME>, and is whole at its </function>; after it, a <function= opens
    another call in the same block. A call left open at the end of the text (a truncated output) is a
    __parse_error__ call, which the runners count as a failed call rather than no call, and ends the
    parse. `tools`, the request's, type the values."""
    schemas = _properties(tools)
    calls: list[dict[str, Any]] = []
    opened = _OPEN_RE.search(text)
    while opened is not None:
        named = _NAME_END_RE.search(text, opened.end())
        if named is None:
            return calls + [_open(text[opened.start():])]
        name = text[opened.end():named.start()].strip()
        if named.group(0) == "</function>":  # the name never closed: the call ends here, with no arguments
            calls.append(_call(name, "", schemas))
            at = named.end()
        else:
            close = text.find("</function>", named.end())
            if close < 0:
                return calls + [_open(text[opened.start():])]
            calls.append(_call(name, text[named.end():close], schemas))
            at = close + len("</function>")
        opened = _NEXT_RE.match(text, at) or _OPEN_RE.search(text, at)
    return calls


def missing_weights(checkpoint_dir: Path, base_dir: Path) -> dict[str, Any]:
    """Nothing: these families save every tensor vLLM declares."""
    return {}
