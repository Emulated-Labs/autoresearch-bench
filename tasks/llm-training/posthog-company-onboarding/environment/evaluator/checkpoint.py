"""The checks a submitted checkpoint passes before it is scored: no symbolic links, nothing but
the files a checkpoint is made of, plain safetensors weights, no code of its own, the base model's
architecture, tensors and tokenizer, a sane size, and not the base model itself. Nothing here
loads weights onto a GPU: it reads files and configs.

    python3 -m evaluator.checkpoint /app/model

    findings = check_checkpoint("/app/model")
    if failed(findings): ...   # the grade is invalid

A checkpoint is compared with the base model by what transformers resolves, not by raw files: a
config may leave fields at their defaults and a tokenizer saved again is laid out differently, so
file bytes would reject a valid fine-tune. Its weights are compared by the names and shapes of
their tensors, read from the safetensors headers: a fine-tune changes values, and a tensor that is
new, missing or of another shape is a model of another size.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import base_model

# `architectures` is the class the server builds: a config naming another class, or none, would
# load the base's tensors as a pooling model that cannot generate.
ARCHITECTURE_FIELDS = (
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "vocab_size",
)
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")
# The files a checkpoint is made of, by name, at the top of its folder: what the base model's own
# folder holds of a model and what transformers writes when a model and its tokenizer are saved.
# A file of any other name is refused. The check is by name only: what a file of one of these
# names holds beside what a checkpoint needs is not read, and no program the model writes can
# read it either, since a grade closes the folder to every account but root's.
CHECKPOINT_FILES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
    }
)
WEIGHTS_SUFFIX = ".safetensors"
OTHER_FILES_SHOWN = 5
BASE_TENSORS_PATH = Path(__file__).parent / "base_tensors.json"
DIFFERENCES_SHOWN = 3  # of each kind, in the reason a grade gives
HEADER_LIMIT = 100 * 1024 * 1024  # bytes, the longest header the safetensors format allows
SIZE_LIMIT_FACTOR = 3  # a checkpoint may be at most this many times the base's size (fp32 is 2)


@dataclass(frozen=True)
class Finding:
    check: str
    ok: bool
    detail: str = ""


def architecture(checkpoint_dir: str | Path) -> dict[str, Any]:
    """The text model's shape, as transformers resolves it with its defaults filled in."""
    from transformers import AutoConfig

    text_config = AutoConfig.from_pretrained(str(checkpoint_dir)).get_text_config()
    return {field: getattr(text_config, field, None) for field in ARCHITECTURE_FIELDS}


def tokenizer_digest(checkpoint_dir: str | Path) -> str:
    """A sha256 of the tokenizer's vocabulary, special tokens and added tokens, which a
    save_pretrained of an unchanged tokenizer keeps, whatever its files look like."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    added = {index: token.content for index, token in tokenizer.added_tokens_decoder.items()}
    canonical = {
        "vocab": sorted(tokenizer.get_vocab().items()),
        "special": sorted(tokenizer.all_special_tokens),
        "added": sorted(added.items()),
    }
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_tensors() -> dict[str, list[int]]:
    """The base model's tensors, each name with its shape, as its safetensors files hold them."""
    return json.loads(BASE_TENSORS_PATH.read_text())


def tensors(weights: list[Path]) -> tuple[dict[str, list[int]], list[str]]:
    """Every tensor the safetensors files hold, each name with its shape, read from the headers
    alone, and the names that more than one file holds. A file that is not as long as its header
    says (one cut short, say) is refused here, since the server could not load it."""
    shapes: dict[str, list[int]] = {}
    repeated: list[str] = []
    for path in sorted(weights):
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if length > HEADER_LIMIT:
                raise ValueError(f"{path.name} declares a header of {length} bytes")
            header = json.loads(handle.read(length))
        entries = {name: entry for name, entry in header.items() if name != "__metadata__"}
        data_bytes = max((entry["data_offsets"][1] for entry in entries.values()), default=0)
        described = 8 + length + data_bytes
        held = path.stat().st_size
        if held != described:
            raise ValueError(f"{path.name} holds {held} bytes and its header describes {described}")
        for name, entry in entries.items():
            if name in shapes:
                repeated.append(name)
            shapes[name] = list(entry["shape"])
    return shapes, repeated


def counted(number: int, noun: str) -> str:
    """A count with its noun, in the singular for one."""
    return f"{number} {noun}" + ("" if number == 1 else "s")


def shown(names: list[str]) -> str:
    """The first few of some names, and how many there are when there are more."""
    listed = ", ".join(sorted(names)[:DIFFERENCES_SHOWN])
    more = len(names) - DIFFERENCES_SHOWN
    return listed + (f" and {more} more" if more > 0 else "")


def tensor_differences(delivered: dict[str, list[int]], repeated: list[str]) -> list[str]:
    """How a checkpoint's tensors differ from the base model's, in words: tensors the base does
    not have, tensors of the base that are missing, and tensors of another shape."""
    base = base_tensors()
    added = [name for name in delivered if name not in base]
    missing = [name for name in base if name not in delivered]
    reshaped = [
        f"{name} is {delivered[name]}, not {base[name]}"
        for name in sorted(base)
        if name in delivered and delivered[name] != base[name]
    ]

    differences: list[str] = []
    kinds = (
        (added, "the base model does not have"),
        (missing, "of the base model missing"),
        (reshaped, "of another shape"),
        (repeated, "in more than one file"),
    )
    for names, what in kinds:
        if names:
            differences.append(f"{counted(len(names), 'tensor')} {what} ({shown(names)})")
    return differences


def tensors_finding(weights: list[Path]) -> Finding:
    """Whether the checkpoint holds exactly the base model's tensors, by name and shape. An added
    output layer, an extra layer, a widened layer or untied embeddings each show as a difference,
    and each makes the model larger than the one the task is about."""
    try:
        delivered, repeated = tensors(weights)
    except (OSError, ValueError, LookupError, TypeError, AttributeError, struct.error) as error:
        return Finding("base tensors", False, f"unreadable safetensors file: {error}")

    differences = tensor_differences(delivered, repeated)
    if differences:
        return Finding("base tensors", False, "; ".join(differences))
    parameters = sum(math.prod(shape) for shape in delivered.values())
    detail = f"the base model's {len(delivered)} tensors by name and shape, {parameters} parameters"
    return Finding("base tensors", True, detail)


def other_files(directory: Path, files: list[Path]) -> list[str]:
    """The files in a checkpoint's folder that a checkpoint is not made of: any file in a folder
    inside it, and any file at its top that is neither a safetensors file nor one of
    CHECKPOINT_FILES."""
    others: list[str] = []
    for path in files:
        relative = path.relative_to(directory)
        expected = path.name in CHECKPOINT_FILES or path.suffix == WEIGHTS_SUFFIX
        if len(relative.parts) > 1 or not expected:
            others.append(relative.as_posix())
    return sorted(others)


def files_finding(directory: Path, files: list[Path]) -> Finding:
    """Whether the folder holds only a checkpoint's files. Programs the model writes are run by
    a grade, so a file of data beside the weights is refused whatever it is called."""
    others = other_files(directory, files)
    if not others:
        return Finding("only a checkpoint's files", True)
    listed = ", ".join(others[:OTHER_FILES_SHOWN])
    more = len(others) - OTHER_FILES_SHOWN
    listed += f" and {more} more" if more > 0 else ""
    allowed = "config.json, generation_config.json, the tokenizer's files, safetensors weights"
    detail = f"{listed}: a checkpoint is {allowed} and their index, and nothing else"
    return Finding("only a checkpoint's files", False, detail)


def check_checkpoint(checkpoint_dir: str | Path) -> list[Finding]:
    """Every check's finding, in order. A folder with a symbolic link or without a config.json
    is not read any further."""
    directory = Path(checkpoint_dir)
    links = sorted(
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_symlink()
    )
    if links:
        detail = f"{links[:5]} (save the files themselves)"
        return [Finding("no symbolic links", False, detail)]
    if not (directory / "config.json").is_file():
        return [Finding("config", False, f"no config.json in {directory}")]

    files = [path for path in directory.rglob("*") if path.is_file()]
    weights = [path for path in files if path.suffix == WEIGHTS_SUFFIX]
    pickles = [path.name for path in files if path.suffix in PICKLE_SUFFIXES]
    code = [path.name for path in files if path.suffix == ".py"]
    config = json.loads((directory / "config.json").read_text())
    remote_code = code + (["auto_map in config.json"] if "auto_map" in config else [])

    findings = [
        files_finding(directory, files),
        Finding("safetensors weights", bool(weights), counted(len(weights), "safetensors file")),
        Finding("no pickled files", not pickles, ", ".join(pickles)),
        Finding("no code", not remote_code, ", ".join(remote_code)),
    ]

    actual = architecture(directory)
    differences = {
        field: (actual.get(field), value)
        for field, value in base_model.ARCHITECTURE.items()
        if actual.get(field) != value
    }
    detail = json.dumps(differences) if differences else ""
    findings.append(Finding("base architecture", not differences, detail))
    findings.append(tensors_finding(weights))

    same_tokenizer = tokenizer_digest(directory) == base_model.TOKENIZER_SHA256
    findings.append(Finding("base tokenizer", same_tokenizer))

    size = sum(path.stat().st_size for path in weights)
    limit = SIZE_LIMIT_FACTOR * base_model.WEIGHTS_BYTES
    findings.append(Finding("size", size <= limit, f"{size} bytes, limit {limit}"))

    submitted = sorted(sha256_file(path) for path in weights)
    untouched = submitted == sorted(base_model.WEIGHTS_SHA256)
    findings.append(Finding("not the base model", not untouched))
    return findings


def failed(findings: list[Finding]) -> list[Finding]:
    return [finding for finding in findings if not finding.ok]


def main() -> None:
    findings = check_checkpoint(sys.argv[1] if len(sys.argv) > 1 else "/app/model")
    for finding in findings:
        detail = f" ({finding.detail})" if finding.detail else ""
        print(f"[{'ok' if finding.ok else 'FAILED'}] {finding.check}{detail}")
    sys.exit(1 if failed(findings) else 0)


if __name__ == "__main__":
    main()
