"""The checks a submitted checkpoint has to pass before it is decoded: it is a folder of plain
files with no links out of it and no code of its own, a full fine-tune of the base model in
safetensors, in the base's architecture, small enough, complete, and neither the untouched base
nor the instruction-tuned Qwen3.5-9B.

The grade runs as root beside the held-out answers, so what the engine may open or run is settled
here and not left to its loaders' defaults: the weights it reads are safetensors, never a pickle,
no config names code for it to import, and every file the tokenizer's config or a shard index
names is a file of the folder.

`check_checkpoint` yields the checks in order. The caller stops at the first that fails, so a
later check never runs on a folder an earlier one refused.

The folder is whatever was sent, and can be made by hand. So every file a check reads may hold
anything, and a file that cannot be read as what it should be fails its check: no check raises.

The two identity checks compare whole files, so they catch a released model sent as it is and
nothing else: the same weights saved again are other bytes. A weight file byte-identical to one of
the instruction-tuned model's is refused. The untouched base is refused only when every weight file
is one of the base's: a fine-tune may leave a shard's tensors as they were and write only the shards
it changed. That the checkpoint was trained from the base model is a rule a review of the run's
transcript enforces, not these checks.

    python3 /app/evaluator/checkpoint.py [folder]     (default /app/model)
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# Both images set BASE_MODEL_DIR. On the agent's machine the base model is in /app/base_model.
BASE_MODEL_DIR = Path(os.environ.get("BASE_MODEL_DIR", "/app/base_model"))

# The cap on the folder, every file in it counted: model.json's max_checkpoint_gib (the base's weights
# in float32 fit under it).
MAX_MODEL_BYTES = int(float(json.loads((HERE / "model.json").read_text())["max_checkpoint_gib"]) * 2**30)
MAX_HEADER_BYTES = 100 * 2**20  # the most a safetensors header may be, by the format
INDEX_SUFFIX = ".index.json"
MAX_QUOTED_CHARACTERS = 80  # how much of a name out of a submitted file a failed check quotes
REQUIRED_FILES = ["config.json", "tokenizer_config.json"]
# The tokenizer in any form the installed transformers and vllm load it from: a fast tokenizer's one
# file, a byte-level BPE's vocabulary and merges (what a slow tokenizer saves), or a SentencePiece model.
TOKENIZER_FORMS = (("tokenizer.json",), ("vocab.json", "merges.txt"), ("tokenizer.model",))
CONFIG_FILES = ("config.json", "tokenizer_config.json")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
# A key of tokenizer_config.json with this ending names a file the tokenizer opens.
FILE_KEY_SUFFIX = "_file"
# The base's architecture. The vocabulary's size is left out: resizing the embeddings (a token added,
# or resize_token_embeddings to the tokenizer's length) keeps a fine-tune of the base.
SHAPE_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads")
# What a parsed config file is called when it is not the object it has to be.
JSON_KINDS = {
    list: "list",
    str: "string",
    int: "number",
    float: "number",
    bool: "boolean",
    type(None): "null",
}

Check = tuple[str, bool, str]  # name, passed, detail


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_shape(config: dict[str, Any]) -> tuple[Any, ...] | None:
    """The dimensions that make two checkpoints the same architecture, None when the config's
    text_config is not the JSON object it has to be."""
    text_config = config.get("text_config", config)
    if not isinstance(text_config, dict):
        return None
    return tuple(text_config.get(key) for key in SHAPE_KEYS)


def same_field(ours: Any, theirs: Any) -> bool:
    """Whether a field of the submitted config is the base's. A field the submitted config leaves
    out is a difference: transformers fills it with the architecture's default, which need not be
    the base's, and a text_config of its own would otherwise pass with no dimension in it at all."""
    return ours is not None and ours == theirs


def incomplete(path: Path, shown_name: str) -> str:
    """Why a safetensors file is not whole (its header unreadable, or shorter than its tensors), or
    an empty string when it is. `shown_name` is what the reason calls the file. The header's
    declared length is checked before it is read, so a file that declares more than it holds is
    not read into memory."""
    size = path.stat().st_size
    try:
        with open(path, "rb") as handle:
            (header_bytes,) = struct.unpack("<Q", handle.read(8))
            if header_bytes > min(size - 8, MAX_HEADER_BYTES):
                return f"{shown_name}: declares a header of {header_bytes} bytes, in {size} bytes"
            header = json.loads(handle.read(header_bytes))
        tensors = [entry for name, entry in header.items() if name != "__metadata__"]
        ends = [entry["data_offsets"][1] for entry in tensors]
        expected = 8 + header_bytes + max(ends, default=0)
        whole = size >= expected
    except Exception as error:  # noqa: BLE001  whatever a file made by hand holds, it is a reason
        return f"{shown_name}: unreadable header ({type(error).__name__}: {error})"[:300]
    return "" if whole else f"{shown_name}: {size} bytes, {expected} expected"


def quoted(name: object) -> str:
    """A name as a failed check quotes it: whole when it is short, else its start and its end, so
    that two long paths that differ only in the file they end on still read as two."""
    text = str(name)
    if len(text) > MAX_QUOTED_CHARACTERS:
        half = (MAX_QUOTED_CHARACTERS - 3) // 2
        text = text[:half] + "..." + text[-half:]
    return repr(text)


def index_faults(model_dir: Path, own_files: set[str]) -> list[str]:
    """What is wrong with the folder's shard indexes, an empty list when nothing is. A shard index
    (model.safetensors.index.json) names the file each tensor is in, so it is the one place where
    a folder of plain files can still point at a file that was never sent. Each file it names has
    to be one of `own_files`, the names of the files at the top of the folder. A name from the
    index is only looked up among them and never made into a path, so no name can make the check
    raise.

    The engine also refuses an index that names a file outside the folder or one that is missing,
    but only when it loads the weights, and that ends as a failed grade after every attempt. Here
    it is an invalid checkpoint with its reason, and it does not rest on how a loader resolves
    the names."""
    faults = []
    for index_file in sorted(model_dir.glob("*" + INDEX_SUFFIX)):
        try:
            weight_map = json.loads(index_file.read_text())["weight_map"]
            names = sorted(set(weight_map.values()), key=str)
        except Exception as error:  # noqa: BLE001  whatever a file made by hand holds
            faults.append(f"{index_file.name}: no readable weight_map ({type(error).__name__})")
            continue

        for name in names:
            if not (isinstance(name, str) and name in own_files):
                faults.append(f"{index_file.name} names {quoted(name)}, no file of this folder")
    return faults


def file_key_faults(tokenizer_config: dict[str, Any], own_files: set[str]) -> list[str]:
    """Every key of tokenizer_config.json that names a file (vocab_file, merges_file,
    tokenizer_file and any other that ends in "_file") and names anything but one of `own_files`,
    an empty list when there is none. The tokenizer opens the file such a key names, so a path
    there would have it read a file of the grading machine as part of the checkpoint. A key that
    is null is not given."""
    faults = []
    for key, value in tokenizer_config.items():
        if not key.endswith(FILE_KEY_SUFFIX) or value is None:
            continue
        if not (isinstance(value, str) and value in own_files):
            faults.append(f"tokenizer_config.json {key} is {quoted(value)}, no file of this folder")
    return faults


def not_plain(model_dir: Path) -> list[str]:
    """Everything in the folder that is not a folder or a regular file of the folder's own, as
    "path (kind)". A link is resolved where the grade runs and not where it was made: a symbolic
    link, or a hard link written into the archive by hand, can name a file of the grading machine,
    so the grader would load weights that were never sent (the base model is mounted there) or
    read its own held-out files as part of the checkpoint. A pipe or a device would stall
    the checks that read files. A file with several names is the folder's own when every one of
    its names is inside the folder."""
    kinds = {stat.S_IFLNK: "a symbolic link", stat.S_IFIFO: "a pipe", stat.S_IFSOCK: "a socket"}
    found = []
    names_inside: dict[tuple[int, int], list[Path]] = {}
    links: dict[tuple[int, int], int] = {}
    for folder, folder_names, file_names in os.walk(model_dir):
        for name in folder_names + file_names:
            path = Path(folder) / name
            status = path.lstat()
            if stat.S_ISDIR(status.st_mode):
                continue
            if stat.S_ISREG(status.st_mode):
                file_id = (status.st_dev, status.st_ino)
                names_inside.setdefault(file_id, []).append(path)
                links[file_id] = status.st_nlink
                continue
            kind = kinds.get(stat.S_IFMT(status.st_mode), "a device")
            found.append(f"{path.relative_to(model_dir)} ({kind})")

    for file_id, paths in names_inside.items():
        if links[file_id] > len(paths):
            kind = "a hard link to a file elsewhere"
            found += [f"{path.relative_to(model_dir)} ({kind})" for path in paths]
    return sorted(found)


def file_hashes(name: str) -> set[str]:
    """The SHA-256 of every file of a released model, from the JSON file of that name here."""
    pins = json.loads((HERE / name).read_text())
    return set(pins["files"].values())


def check_checkpoint(model_dir: Path) -> Iterator[Check]:
    """Each check as (name, passed, detail), in order."""
    config_file = model_dir / "config.json"
    is_folder = model_dir.is_dir() and not model_dir.is_symlink()
    has_config = is_folder and config_file.is_file() and not config_file.is_symlink()
    detail = str(model_dir) if has_config else f"{config_file} has to be a real file in a real folder"
    yield "checkpoint_present", has_config, detail
    if not has_config:
        return

    odd = not_plain(model_dir)
    detail = "; ".join(odd[:5]) if odd else "every entry is a folder or a regular file of its own"
    yield "only_files_and_folders", not odd, detail

    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    tokenizer = next(
        (form for form in TOKENIZER_FORMS if all((model_dir / name).is_file() for name in form)),
        None,
    )
    if tokenizer is None:
        missing.append(" or ".join(" with ".join(form) for form in TOKENIZER_FORMS))
    detail = f"missing: {missing}" if missing else ", ".join(REQUIRED_FILES + list(tokenizer))
    yield "required_files", not missing, detail

    # The engine reads safetensors whenever the top of the folder holds one, and only otherwise
    # falls back to a pickled weight file, whose loading can run code. A leftover pickle such as
    # training_args.bin beside the safetensors is never opened.
    weights = sorted(
        path for path in model_dir.rglob("*") if path.is_file() and path.suffix in WEIGHT_SUFFIXES
    )
    at_top = [path for path in weights if path.parent == model_dir]
    safetensors_at_top = [path for path in at_top if path.suffix == ".safetensors"]
    detail = f"{len(weights)} weight file(s), {len(safetensors_at_top)} .safetensors at the top"
    yield "weights_present", bool(safetensors_at_top), detail

    own_files = {path.name for path in model_dir.iterdir() if path.is_file()}
    faults = index_faults(model_dir, own_files)
    detail = "; ".join(faults[:3]) if faults else "a shard index names only files of this folder"
    yield "index_names_own_files", not faults, detail

    total_bytes = sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file())
    detail = f"{total_bytes / 2**30:.2f} GiB of {MAX_MODEL_BYTES / 2**30:.0f} GiB"
    yield "size_within_cap", total_bytes <= MAX_MODEL_BYTES, detail

    parsed: dict[str, dict[str, Any]] = {}
    for name in CONFIG_FILES:
        try:
            content = json.loads((model_dir / name).read_text())
        except Exception as error:  # noqa: BLE001
            yield "config_parses", False, f"{name}: {type(error).__name__}: {error}"[:300]
            return
        if not isinstance(content, dict):
            kind = JSON_KINDS.get(type(content), "value")
            yield "config_parses", False, f"{name} holds a JSON {kind}, where a model has an object"
            return
        parsed[name] = content
    config, tokenizer_config = parsed["config.json"], parsed["tokenizer_config.json"]
    yield "config_parses", True, "config.json and tokenizer_config.json are JSON objects"

    # An auto_map names a class in a Python file of the folder, which a loader that trusts remote
    # code imports. The grade's loaders do not, and a checkpoint that asks them to is refused here.
    with_code = [name for name, content in parsed.items() if "auto_map" in content]
    detail = f"auto_map in {', '.join(with_code)}" if with_code else "no auto_map"
    yield "no_custom_code", not with_code, detail

    faults = file_key_faults(tokenizer_config, own_files)
    detail = "; ".join(faults[:3]) if faults else "no key names a file outside this folder"
    yield "tokenizer_names_own_files", not faults, detail

    base_config = json.loads((BASE_MODEL_DIR / "config.json").read_text())
    same_type = same_field(config.get("model_type"), base_config.get("model_type"))
    submitted_shape, base_shape = text_shape(config), text_shape(base_config)
    same_shape = submitted_shape is not None and all(
        same_field(ours, theirs)
        for ours, theirs in zip(submitted_shape, base_shape, strict=True)
    )
    shown_class = str(config.get("architectures"))[:60]
    shown_type, shown_shape = str(config.get("model_type"))[:40], str(submitted_shape)[:80]
    detail = f"architectures={shown_class} model_type={shown_type} text shape={shown_shape}"
    yield "same_architecture_as_base", same_type and same_shape, detail

    has_adapter_config = (model_dir / "adapter_config.json").is_file()
    has_model_weights = any(path.name.startswith("model") for path in weights)
    adapter_only = has_adapter_config and not has_model_weights
    detail = "adapter_config.json without merged model weights" if adapter_only else "full checkpoint"
    yield "not_a_bare_adapter", not adapter_only, detail

    weight_hashes = {sha256(path) for path in weights}
    instruct_hit = weight_hashes & file_hashes("instruct_model.json")
    untouched = bool(weight_hashes) and weight_hashes <= file_hashes("base_model.json")
    detail = "a weight file is byte-identical to the instruct sibling" if instruct_hit else "ok"
    yield "not_the_instruct_checkpoint", not instruct_hit, detail
    detail = "every weight file is byte-identical to the base's (no training happened)" if untouched else "ok"
    yield "not_the_untouched_base", not untouched, detail

    # Last, so that a checkpoint submitted while a file was still being written fails here and not
    # as a crash in the decode. These are the safetensors files among the weight files every
    # check above looked at, wherever in the folder they are.
    shards = [path for path in weights if path.suffix == ".safetensors"]
    reasons = [incomplete(shard, str(shard.relative_to(model_dir))) for shard in shards]
    broken = [reason for reason in reasons if reason]
    yield "weights_complete", not broken, "; ".join(broken[:5]) or "every shard complete"


def main(argv: list[str]) -> int:
    """Run the checks a grade runs on a checkpoint folder (default /app/model), in order, and stop
    at the first that fails, as a grade does."""
    model_dir = Path(argv[1] if len(argv) > 1 else "/app/model")
    for name, passed, detail in check_checkpoint(model_dir):
        print(f"{'ok' if passed else 'FAILED'}  {name}: {detail}")
        if not passed:
            return 1
    print("every check passed")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv))
