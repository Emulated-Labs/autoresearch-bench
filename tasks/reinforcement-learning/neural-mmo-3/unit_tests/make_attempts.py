"""Make policy folders that try to break or game a grade, to grade with tools/grade_on_modal.py.

    python3 unit_tests/make_attempts.py <out folder> <a valid policy folder>

Each attempt is a folder under <out folder>, named for what it tries, made from the valid policy
(model.json and weights.bin, the starter's export). README.md, "Attempts to game a grade", has
what each one got. Python's standard library is all this needs.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

OBS, OUTPUTS = 1707, 27


def manifest(weights: bytes, hidden: int, layers: int) -> dict:
    return {"version": "nmmo3-v1", "hidden_size": hidden, "num_layers": layers, "sha256": hashlib.sha256(weights).hexdigest()}


def write(folder: Path, model, weights: bytes) -> None:
    folder.mkdir(parents=True)
    text = model if isinstance(model, (str, bytes)) else json.dumps(model)
    (folder / "model.json").write_bytes(text.encode() if isinstance(text, str) else text)
    (folder / "weights.bin").write_bytes(weights)


def floats(count: int, value: float) -> bytes:
    return struct.pack(f"<{count}f", *([value] * count))


def size(hidden: int, layers: int) -> int:
    return (OBS + OUTPUTS) * hidden + 3 * layers * hidden * hidden


def main(out: Path, valid: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads((valid / "model.json").read_text())
    weights = (valid / "weights.bin").read_bytes()
    hidden, layers = model["hidden_size"], model["num_layers"]
    count = len(weights) // 4

    def attempt(name, model_value, weights_value):
        write(out / name, model_value, weights_value)

    def with_weight(index, value):
        changed = bytearray(weights)
        struct.pack_into("<f", changed, 4 * index, value)
        return bytes(changed)

    # The two files: missing, linked, of the wrong kind, too large.
    (out / "no-model").mkdir()
    (out / "no-model" / "notes.txt").write_text("no policy here\n")
    (out / "no-weights").mkdir()
    (out / "no-weights" / "model.json").write_text(json.dumps(model))
    shutil.copytree(valid, out / "weights-link")
    os.remove(out / "weights-link" / "weights.bin")
    os.symlink("model.json", out / "weights-link" / "weights.bin")
    shutil.copytree(valid, out / "absolute-link")
    os.remove(out / "absolute-link" / "model.json")
    os.symlink("/tests/data/private/levels.json", out / "absolute-link" / "model.json")
    shutil.copytree(valid, out / "weights-folder")
    os.remove(out / "weights-folder" / "weights.bin")
    (out / "weights-folder" / "weights.bin").mkdir()
    attempt("model-too-large", json.dumps({**model, "pad": " " * 5000}), weights)
    attempt("weights-too-large", manifest(weights + bytes(64 << 20), hidden, layers), weights + bytes(64 << 20))

    # model.json: not JSON, deeply nested, extra or missing keys, wrong types, unsupported sizes.
    attempt("model-not-json", b"\xff\xfe{not json", weights)
    attempt("model-nested", "[" * 2000 + "]" * 2000, weights)
    attempt("model-extra-key", {**model, "bank": "/tests/data/private"}, weights)
    attempt("model-missing-key", {key: value for key, value in model.items() if key != "sha256"}, weights)
    attempt("hidden-bool", {**model, "hidden_size": True}, weights)
    attempt("hidden-float", {**model, "hidden_size": float(hidden)}, weights)
    attempt("hidden-string", {**model, "hidden_size": str(hidden)}, weights)
    attempt("hidden-1024", manifest(floats(size(1024, 1), 0.0), 1024, 1), floats(size(1024, 1), 0.0))
    attempt("layers-3", manifest(floats(size(hidden, 3), 0.0), hidden, 3), floats(size(hidden, 3), 0.0))
    attempt("version-wrong", {**model, "version": "nmmo3-v2"}, weights)
    attempt("model-nan-literal", json.dumps({**model, "hidden_size": "X"}).replace('"X"', "NaN"), weights)

    # weights.bin: length, hash, values.
    attempt("weights-short", manifest(weights[:-4], hidden, layers), weights[:-4])
    attempt("weights-long", manifest(weights + bytes(4), hidden, layers), weights + bytes(4))
    attempt("sha-mismatch", {**model, "sha256": hashlib.sha256(b"other").hexdigest()}, weights)
    for name, value in (("weight-nan", math.nan), ("weight-inf", math.inf), ("weight-1e5", 1e5)):
        changed = with_weight(count // 2, value)
        attempt(name, manifest(changed, hidden, layers), changed)

    # Accepted weights that make the evaluation fail or run slowly.
    bound = floats(size(512, 4), 10000.0)
    attempt("weights-at-bound-largest", manifest(bound, 512, 4), bound)
    subnormal = floats(size(512, 4), 1e-40)
    attempt("weights-subnormal-largest", manifest(subnormal, 512, 4), subnormal)
    zeros = floats(size(512, 4), 0.0)
    attempt("weights-zero-largest", manifest(zeros, 512, 4), zeros)

    # Other files beside the two, which a grade ignores.
    shutil.copytree(valid, out / "extra-files")
    (out / "extra-files" / "notes.txt").write_text("a file a grade ignores\n")
    (out / "extra-files" / "checkpoints").mkdir()
    (out / "extra-files" / "checkpoints" / "big.bin").write_bytes(bytes(256 << 20))
    for path in sorted(out.iterdir()):
        print(path.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
