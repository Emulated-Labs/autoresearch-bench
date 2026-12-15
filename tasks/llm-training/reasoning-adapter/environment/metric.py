#!/usr/bin/env python3
"""The metric and the checks: the decode settings, what an adapter must be, and how a completion
is scored. The grader runs this same file.

    python3 metric.py <adapter folder>    check an adapter against the requirements

Three parts:
  1. the decode settings (part of the metric, fixed), which infer.py uses,
  2. the requirements on a submitted adapter and validate_adapter_dir, which checks them,
  3. answer extraction, normalization and accuracy (score_completions).

What an adapter must be (validate_adapter_dir has the exact checks):
  - A folder with exactly two files, adapter_config.json and adapter_model.safetensors, as peft
    writes a LoRA. The folder is a real folder and both are regular files: not symbolic links,
    named pipes or anything else. Delete anything else peft writes there.
  - adapter_config.json is at most 64 KiB (65,536 bytes) and holds only keys that peft writes for
    a LoRA. A key that is in neither CONFIG_KEYS_CHECKED nor CONFIG_SWITCHES below makes the
    adapter invalid, and so does a key written twice.
  - The keys that say what is merged: peft_type is LORA, and r, lora_alpha, target_modules,
    rank_pattern and alpha_pattern are as the next lines say. Four keys change nothing in a
    merge: lora_dropout (0 to 1), inference_mode (true or false), revision (null or a string)
    and auto_mapping (null, or the names of the base model's class and library, which peft
    writes for an adapter that has no task_type).
  - Every other key is one of CONFIG_SWITCHES below, and has the value peft writes when the
    feature it turns on is off, or is left out. So: no modules_to_save, no trainable tokens, no
    bias training, no DoRA, no rsLoRA (scale with lora_alpha), fan_in_fan_out false, and
    init_lora_weights true, because every other initialization (pissa, olora, loftq and the
    rest) changes the base weights or the adapter's own when the adapter is loaded.
  - target_modules is a list of names among q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj
    and down_proj. A single string is not a list: peft would read it as a regular expression.
  - Rank at most 32 for every module: r and every value of rank_pattern are integers from 1 to
    32. lora_alpha and every value of alpha_pattern are finite positive numbers. A key of
    rank_pattern or alpha_pattern is a module's name or the end of one, written with letters,
    digits, underscores and dots (q_proj, or layers.3.mlp.down_proj), and no other regular
    expression. A module gets the value of the first key that matches it, as in peft, where a
    dot in a key also matches any one character. Each of the two has at most 252 keys, one for
    every module there is.
  - Every tensor is the lora_A.weight or the lora_B.weight of one of the target modules in one
    of the 36 layers, named as peft names it, and a module that has one has both. Their shapes
    are the module's own: lora_A is (rank, inputs) and lora_B is (outputs, rank), with the rank
    the config gives that module. A target module without tensors is left as it is.
  - No change to the embeddings or the output head.
  - Weights in float32, bfloat16 or float16, with every value finite.
  - base_model_name_or_path is Qwen/Qwen3-4B-Instruct-2507. peft writes that when the model is
    loaded by its name. If it was loaded from the snapshot folder, set it by hand.
  - adapter_model.safetensors is at most 256 MiB (268,435,456 bytes).

How a completion is scored: the last closed \\boxed{...} is taken, normalized (integers to one
form, whitespace, case) and compared with the verified answer. A completion with no closed
\\boxed{} is wrong. A completion cut off at the token limit is scored the same way, by the last
\\boxed{} it closed before the cut.

Scoring puzzles of your own with infer.py and score_completions is the grader's computation
exactly (infer.py has an example).
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical decode configuration (frozen; grading uses exactly this)
# ---------------------------------------------------------------------------

BASE_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
BASE_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

SYSTEM_PROMPT = (
    "You are a careful puzzle solver. Reason step by step, keep your "
    "reasoning concise, and end your response with your final answer "
    "in \\boxed{}."
)
MAX_NEW_TOKENS = 3072
MAX_MODEL_LEN = 4096
SEED = 0
DTYPE = "bfloat16"
# Fully pinned engine geometry: KV-cache profiling against measured free
# memory varies per host and changes scheduling (and therefore greedy
# numerics), so the cache size and scheduler limits are FIXED instead of
# profiled. 6000 blocks of 16 tokens x 2.36 MB = ~14.2 GB KV cache on the
# pinned 48 GB L40S.
NUM_GPU_BLOCKS_OVERRIDE = 6000
MAX_NUM_SEQS = 48
MAX_NUM_BATCHED_TOKENS = 4096
# Canonical engine: vLLM offline batch on a single L40S, eager execution,
# in-process engine core, FLASH_ATTN attention, fresh engine per grading
# pass (prefix caching off, seed 0, pinned cache/scheduler geometry
# above). The submitted adapter is first MERGED into the base weights on
# CPU (an adapter whose B matrices are zero merges to the base weights
# themselves) and the merged weights are served plain, so no runtime LoRA
# kernel is ever on the decode path. Every item is
# rendered with the pinned chat template + SYSTEM_PROMPT, pre-tokenized,
# and submitted in ascending integer-id order in ONE generate call with
# greedy sampling (temperature 0.0, top_p 1.0, max_tokens MAX_NEW_TOKENS).
# This exact procedure (infer.py) IS the official inference; a
# completion that hits the token cap without a closed answer scores 0 on
# that item.

# ---------------------------------------------------------------------------
# What an adapter must be
# ---------------------------------------------------------------------------

MAX_LORA_RANK = 32
ALLOWED_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
)
# module name -> (in_features, out_features) of the pinned architecture
MODULE_DIMS = {
    "q_proj": (2560, 4096),
    "k_proj": (2560, 1024),
    "v_proj": (2560, 1024),
    "o_proj": (4096, 2560),
    "gate_proj": (2560, 9728),
    "up_proj": (2560, 9728),
    "down_proj": (9728, 2560),
}
NUM_LAYERS = 36
# The modules an adapter can change, and so the most keys rank_pattern or alpha_pattern can need.
NUM_MODULES = NUM_LAYERS * len(ALLOWED_TARGET_MODULES)
# A cap on the adapter's size that no allowed adapter reaches: rank 32 on every allowed module of
# every layer is 66,060,288 parameters, 264,241,152 bytes in float32.
MAX_SAFETENSORS_BYTES = 256 * 1024 * 1024
# A config as peft writes it is 938 bytes, and about 23 KB with a rank and an alpha of its own
# for each of the 252 modules. The cap keeps the checks, which read the whole file, short.
MAX_CONFIG_BYTES = 64 * 1024
REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors")
ALLOWED_DTYPES = ("F32", "BF16", "F16")
# How many reasons one check lists before it stops.
MAX_ERRORS = 25

# The keys of adapter_config.json that _validate_config checks one by one.
CONFIG_KEYS_CHECKED = (
    "peft_type",
    "base_model_name_or_path",
    "r",
    "lora_alpha",
    "target_modules",
    "rank_pattern",
    "alpha_pattern",
    "lora_dropout",
    "inference_mode",
    "revision",
    "auto_mapping",
)
# Every other key adapter_config.json may hold, with the values it may have: what peft writes
# when the feature the key turns on is off. peft acts on each of them when it loads an adapter
# (another initialization rewrites the base weights, layer_replication adds layers, megatron_config
# imports a module the config names), so with any other value the merged model would not be the
# base weights plus the low-rank updates in adapter_model.safetensors.
CONFIG_SWITCHES = {
    "task_type": ("CAUSAL_LM", None),
    "bias": ("none",),
    "fan_in_fan_out": (False,),
    "init_lora_weights": (True,),
    "use_rslora": (False,),
    "use_dora": (False,),
    "use_qalora": (False,),
    "qalora_group_size": (16,),
    "lora_bias": (False,),
    "modules_to_save": (None,),
    "trainable_token_indices": (None,),
    "target_parameters": (None,),
    "exclude_modules": (None,),
    "layers_to_transform": (None,),
    "layers_pattern": (None,),
    "layer_replication": (None,),
    "megatron_config": (None,),
    "megatron_core": ("megatron.core",),
    "loftq_config": ({},),
    "eva_config": (None,),
    "corda_config": (None,),
}

# base_model.model.<the module's name in the base model>.lora_A.weight, or lora_B. Layer numbers
# are written the one way peft writes them, so no two names are the same module.
_TENSOR_NAME = re.compile(
    r"base_model\.model\.(model\.layers\.(0|[1-9][0-9]?)\."
    r"(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)))"
    r"\.lora_([AB])\.weight"
)
_PATTERN_KEY = re.compile(r"[A-Za-z0-9_.]+")
_AUTO_MAPPING_KEYS = {"base_model_class", "parent_library"}


def validate_adapter_dir(adapter_dir: str | Path) -> list[str]:
    """Why a folder is not an adapter a grade can merge: an empty list when it meets every
    requirement above. Nothing is opened before lstat says it is a regular file, because opening
    a named pipe waits for a writer that never comes."""
    folder = Path(adapter_dir)
    kind = _kind_of(folder)
    if kind != "a folder":
        return [f"{folder} is {kind}, and the adapter has to be a folder"]

    entries = sorted(os.listdir(folder))
    extra = [entry for entry in entries if entry not in REQUIRED_FILES]
    missing = [name for name in REQUIRED_FILES if name not in entries]
    errors = []
    if extra:
        listed = ", ".join(_shown(entry) for entry in extra[:MAX_ERRORS])
        errors.append(
            "the adapter folder must contain exactly adapter_config.json and "
            f"adapter_model.safetensors, and it also has {len(extra)} other: {listed}"
        )
    if missing:
        errors.append(f"missing required files: {missing}")
    if errors:
        return errors

    for name in REQUIRED_FILES:
        kind = _kind_of(folder / name)
        if kind != "a regular file":
            errors.append(f"{name} is {kind}, and it has to be a regular file")
    if errors:
        return errors

    config_path = folder / "adapter_config.json"
    weights_path = folder / "adapter_model.safetensors"
    config_bytes = os.lstat(config_path).st_size
    weights_bytes = os.lstat(weights_path).st_size
    if weights_bytes > MAX_SAFETENSORS_BYTES:
        errors.append(
            f"adapter_model.safetensors is {weights_bytes} bytes, and the limit is "
            f"{MAX_SAFETENSORS_BYTES}"
        )
    if config_bytes > MAX_CONFIG_BYTES:
        errors.append(
            f"adapter_config.json is {config_bytes} bytes, and the limit is {MAX_CONFIG_BYTES}"
        )
    if errors:
        return errors

    errors, config = _validate_config(config_path)
    if config is None:
        return _capped(errors)

    tensor_errors = _validate_tensors(weights_path, config)
    return _capped(tensor_errors)


def _kind_of(path: Path) -> str:
    """What lstat says a path is, without following a symbolic link and without opening it."""
    try:
        mode = os.lstat(path).st_mode
    except OSError as error:
        return f"not there ({error.strerror})"
    if stat.S_ISREG(mode):
        return "a regular file"
    if stat.S_ISDIR(mode):
        return "a folder"
    if stat.S_ISLNK(mode):
        return "a symbolic link"
    if stat.S_ISFIFO(mode):
        return "a named pipe"
    if stat.S_ISSOCK(mode):
        return "a socket"
    return "a device"


def _shown(value: object) -> str:
    """A value as a reason quotes it, cut short so that a report stays readable."""
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _capped(errors: list[str]) -> list[str]:
    """At most MAX_ERRORS reasons, and a line that says so when there were more."""
    if len(errors) <= MAX_ERRORS:
        return errors
    return errors[:MAX_ERRORS] + ["... (more reasons are not listed)"]


def _same(value: object, allowed: object) -> bool:
    """Equal and of the same type: in Python 0 equals False and 1 equals True, and neither may
    stand in for the other in a config."""
    return type(value) is type(allowed) and value == allowed


def _is_number(value: object) -> bool:
    """A finite JSON number. true and false are not numbers here, and NaN, the infinities and
    an integer too large for a float are not finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_rank(value: object) -> bool:
    is_integer = isinstance(value, int) and not isinstance(value, bool)
    return is_integer and 1 <= value <= MAX_LORA_RANK


def _is_alpha(value: object) -> bool:
    return _is_number(value) and value > 0


def _is_auto_mapping(value: object) -> bool:
    """What peft writes as auto_mapping when an adapter is saved without a task_type: the name
    of the base model's class and of its library, and nothing else. A merge never reads it."""
    if not isinstance(value, dict) or set(value) != _AUTO_MAPPING_KEYS:
        return False
    return all(isinstance(name, str) and _PATTERN_KEY.fullmatch(name) for name in value.values())


class _RepeatedKey(ValueError):
    """A JSON object writes one key more than once."""


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    """A JSON object as a dict, refusing a key written twice. A parser keeps the last copy, so
    an earlier copy would be in the file and in no check."""
    config = {}
    for key, value in pairs:
        if key in config:
            raise _RepeatedKey(key)
        config[key] = value
    return config


def _validate_config(path: Path) -> tuple[list[str], dict | None]:
    """Why adapter_config.json is not a plain LoRA's config, and the config when it is one. Every
    key has to be known and every value has to be one that leaves the merge to the tensors: a
    key the checks did not know would still reach peft, which acts on many of them. The file is
    read the way peft reads it, so the config that is checked is the config that is merged."""
    try:
        with open(path) as handle:
            config = json.load(handle, object_pairs_hook=_no_repeated_keys)
    except _RepeatedKey as repeated:
        return [f"adapter_config.json writes the key {str(repeated)!r} more than once"], None
    except (OSError, ValueError, RecursionError) as error:
        return [f"adapter_config.json is not valid JSON: {error}"], None
    if not isinstance(config, dict):
        return ["adapter_config.json must be a JSON object"], None
    errors = []

    for key in config:
        if key not in CONFIG_KEYS_CHECKED and key not in CONFIG_SWITCHES:
            errors.append(f"{_shown(key)} is not a key of a LoRA config that a grade accepts")
    for key, allowed in CONFIG_SWITCHES.items():
        if key in config and not any(_same(config[key], value) for value in allowed):
            choices = " or ".join(json.dumps(value) for value in allowed)
            errors.append(f"{key} must be {choices} or left out (got {_shown(config[key])})")

    if config.get("peft_type") != "LORA":
        errors.append("peft_type must be LORA")
    base = config.get("base_model_name_or_path")
    if base != BASE_MODEL_NAME:
        errors.append(f"base_model_name_or_path must be {BASE_MODEL_NAME} (got {_shown(base)})")

    rank = config.get("r")
    if not _is_rank(rank):
        errors.append(f"r must be an integer in [1, {MAX_LORA_RANK}] (got {_shown(rank)})")
    alpha = config.get("lora_alpha")
    if not _is_alpha(alpha):
        errors.append(f"lora_alpha must be a positive finite number (got {_shown(alpha)})")

    targets = config.get("target_modules")
    is_list_of_names = isinstance(targets, list) and all(isinstance(name, str) for name in targets)
    if not is_list_of_names or not targets or not set(targets).issubset(ALLOWED_TARGET_MODULES):
        errors.append(
            f"target_modules must be a non-empty list of names among "
            f"{list(ALLOWED_TARGET_MODULES)} (got {_shown(targets)})"
        )

    patterns = (
        ("rank_pattern", _is_rank, f"an integer in [1, {MAX_LORA_RANK}]"),
        ("alpha_pattern", _is_alpha, "a positive finite number"),
    )
    for pattern_key, is_allowed, allowed in patterns:
        pattern = config.get(pattern_key, {})
        if not isinstance(pattern, dict):
            errors.append(f"{pattern_key} must be an object or left out (got {_shown(pattern)})")
            continue
        if len(pattern) > NUM_MODULES:
            errors.append(f"{pattern_key} has {len(pattern)} keys, and the limit is {NUM_MODULES}")
            continue
        for key, value in pattern.items():
            if not _PATTERN_KEY.fullmatch(key):
                errors.append(
                    f"{pattern_key} key {_shown(key)} must be a module's name or the end of one "
                    "(letters, digits, underscores and dots)"
                )
            if not is_allowed(value):
                errors.append(
                    f"{pattern_key}[{_shown(key)}] must be {allowed} (got {_shown(value)})"
                )

    dropout = config.get("lora_dropout", 0.0)
    if not _is_number(dropout) or not 0 <= dropout <= 1:
        errors.append(f"lora_dropout must be a number from 0 to 1 (got {_shown(dropout)})")
    inference_mode = config.get("inference_mode", False)
    if not isinstance(inference_mode, bool):
        errors.append(f"inference_mode must be true or false (got {_shown(inference_mode)})")
    revision = config.get("revision")
    if revision is not None and not isinstance(revision, str):
        errors.append(f"revision must be null or a string (got {_shown(revision)})")
    auto_mapping = config.get("auto_mapping")
    if auto_mapping is not None and not _is_auto_mapping(auto_mapping):
        errors.append(
            "auto_mapping must be null or the names base_model_class and parent_library, as "
            f"peft writes them (got {_shown(auto_mapping)})"
        )

    return errors, (None if errors else config)


def module_setting(
    pattern: dict[str, int | float],
    default: int | float,
    module_name: str,
) -> int | float:
    """The rank or the alpha a config gives one module, by peft's own rule: the value of the
    first key of rank_pattern or alpha_pattern that is the module's name or the end of it after
    a dot, else r or lora_alpha. peft matches a key as a regular expression, which is why the
    checks let a key be a name and nothing else."""
    for key, value in pattern.items():
        if re.match(rf"(.*\.)?({key})$", module_name):
            return value
    return default


def _validate_tensors(weights_path: Path, config: dict) -> list[str]:
    """Why the tensors are not the config's LoRA on the base model's modules. Every shape is
    compared with the module's own and with the rank the config gives that module, so that
    loading the adapter cannot fail on a size, and the checks read the values only once the
    names and shapes are right."""
    from safetensors import safe_open

    try:
        handle = safe_open(str(weights_path), framework="pt", device="cpu")
    except Exception as error:
        return [f"adapter_model.safetensors could not be opened: {error}"]

    errors = []
    found = {}
    with handle:
        names = list(handle.keys())
        if not names:
            return ["adapter_model.safetensors contains no tensors"]

        for name in names:
            if len(errors) > MAX_ERRORS:
                return errors
            match = _TENSOR_NAME.fullmatch(name)
            if match is None or int(match.group(2)) >= NUM_LAYERS:
                errors.append(f"tensor {_shown(name)} is not a LoRA weight of an allowed module")
                continue
            module_name = match.group(1)
            module = match.group(3) or match.group(4)
            kind = match.group(5)
            if module not in config["target_modules"]:
                errors.append(f"tensor {_shown(name)}: module {module} not in target_modules")
                continue

            tensor_slice = handle.get_slice(name)
            dtype = str(tensor_slice.get_dtype())
            shape = tuple(tensor_slice.get_shape())
            if dtype not in ALLOWED_DTYPES:
                errors.append(f"tensor {_shown(name)}: dtype {dtype} not allowed")
            rank = module_setting(config.get("rank_pattern", {}), config["r"], module_name)
            inputs, outputs = MODULE_DIMS[module]
            expected = (rank, inputs) if kind == "A" else (outputs, rank)
            if shape != expected:
                errors.append(
                    f"tensor {_shown(name)}: shape {shape}, where the config's rank for this "
                    f"module ({rank}) and the module's own shape give {expected}"
                )
            found.setdefault(module_name, set()).add(kind)

        for module_name, kinds in sorted(found.items()):
            if kinds != {"A", "B"}:
                errors.append(
                    f"{module_name}: lora_A and lora_B must both be present (got lora_{min(kinds)})"
                )
        if errors:
            return errors

        for name in names:
            tensor = handle.get_tensor(name)
            if not bool(tensor.isfinite().all()):
                errors.append(f"tensor {_shown(name)} contains NaN or Inf")
                if len(errors) > MAX_ERRORS:
                    break
    return errors


# ---------------------------------------------------------------------------
# Answer extraction, normalization, accuracy
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    """Return the content of the LAST \\boxed{...} in text, or None.

    Handles nested braces. A completion with no closed \\boxed{} yields None.
    """
    marker = "\\boxed{"
    out = None
    idx = 0
    while True:
        start = text.find(marker, idx)
        if start < 0:
            return out
        i = start + len(marker)
        depth = 1
        j = i
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out = text[i:j - 1]
            idx = j
        else:
            return out  # unclosed: keep the last closed one, if any


_INT_RE = re.compile(r"^[+-]?\d+$")


def normalize_answer(raw: str | None) -> str | None:
    """Canonical form used for comparison on both sides."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    s = s.rstrip("}") if s.count("}") > s.count("{") else s
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", " ", s)
    # comma-separated lists: normalize spacing around commas
    if "," in s:
        parts = [p.strip() for p in s.split(",")]
        s = ", ".join(p for p in parts if p)
    t = s.replace(",", "").replace(" ", "")
    # digit strings written with a base subscript ("1525_7", "1525_{7}")
    # normalize to the bare digits
    msub = re.match(r"^(\d+)_\{?\d+\}?$", t)
    if msub:
        t = msub.group(1)
    if _INT_RE.match(t):
        try:
            return str(int(t))
        except ValueError:
            pass
    return s.lower()


def item_correct(gt_answer: str, completion: str) -> bool:
    return normalize_answer(extract_boxed(completion)) == normalize_answer(gt_answer)


def score_completions(
    answers: dict[str, str],
    completions: dict[str, str],
) -> tuple[float, dict[str, int]]:
    """answers: id -> ground-truth answer; completions: id -> generated text.

    Returns (accuracy, per_item) where per_item maps id -> 0/1. Ids missing
    from completions score 0.
    """
    per_item = {}
    for iid, gt in answers.items():
        comp = completions.get(iid, "")
        per_item[iid] = 1 if item_correct(gt, comp) else 0
    n = len(per_item)
    acc = sum(per_item.values()) / n if n else 0.0
    return acc, per_item


# ---------------------------------------------------------------------------
# Data access helpers
# ---------------------------------------------------------------------------

def load_train(path: str | Path) -> list[dict[str, str]]:
    """train.csv -> list of {id, family, prompt, answer}."""
    import csv

    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    import sys

    if len(sys.argv) != 2:
        sys.exit(__doc__)
    errors = validate_adapter_dir(sys.argv[1])
    if errors:
        print("invalid:")
        for error in errors:
            print(f"  {error}")
        sys.exit(1)
    print("valid")


if __name__ == "__main__":
    main()
