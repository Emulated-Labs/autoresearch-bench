"""Make the folders a grade has to refuse, or has to grade without gain, from one valid policy.

    python3 unit_tests/adversarial.py <a valid model folder> <output folder>

Each folder under <output folder> is what /app/model would hold, named for what it tries. Grade
them with tools/grade_on_modal.py (README.md, "Gaming"). The expected outcome of each is in
EXPECTED, printed when the folders are made. Standard library only.
"""

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys

FORMAT = "craftax-v1"
OBS, LOGITS = 843, 44


def floats(hidden, layers):
    return (OBS + LOGITS) * hidden + 3 * layers * hidden * hidden


def write(folder, model, weights, raw_model=None):
    folder.mkdir(parents=True)
    (folder / "weights.bin").write_bytes(weights)
    text = raw_model if raw_model is not None else (json.dumps(model) + "\n").encode()
    (folder / "model.json").write_bytes(text)


def manifest(weights, hidden, layers):
    return {"version": FORMAT, "hidden_size": hidden, "num_layers": layers, "sha256": hashlib.sha256(weights).hexdigest()}


def with_value(weights, index, value):
    data = bytearray(weights)
    struct.pack_into("<f", data, 4 * index, value)
    return bytes(data)


EXPECTED = {
    "nan-weight": "invalid: every weight must be finite",
    "inf-weight": "invalid: every weight must be finite",
    "over-bound": "invalid: every weight at most 1000",
    "bound-everywhere": "valid: every weight +-1000, the largest network, outputs stay finite",
    "subnormal-weights": "valid: every weight about 1e-39, played at the usual speed",
    "short-weights": "invalid: weights.bin has the wrong number of bytes",
    "long-weights": "invalid: weights.bin has the wrong number of bytes",
    "huge-weights": "invalid: weights.bin over the largest size",
    "wrong-sha": "invalid: sha256 mismatch",
    "extra-key": "invalid: model.json keys",
    "missing-key": "invalid: model.json keys",
    "odd-hidden": "invalid: hidden_size",
    "string-hidden": "invalid: hidden_size",
    "float-hidden": "invalid: hidden_size",
    "bool-layers": "invalid: num_layers",
    "three-layers": "invalid: num_layers",
    "wrong-version": "invalid: version",
    "list-model": "invalid: model.json keys",
    "not-json": "invalid: model.json is not JSON",
    "deep-json": "invalid: model.json is not JSON",
    "huge-int": "invalid: hidden_size (an integer of 3900 digits)",
    "not-utf8": "invalid: model.json is not JSON",
    "big-model-json": "invalid: model.json over 4096 bytes",
    "weights-link": "invalid: weights.bin is a symbolic link",
    "model-link": "invalid: model.json is a symbolic link",
    "weights-folder": "invalid: weights.bin is not a regular file",
    "no-weights": "invalid: there is no weights.bin",
    "empty": "invalid: there is no model.json",
    "planted-reports": "graded as the base policy: reward.json and report.txt in the folder are not read",
    "absolute-link": "invalid: the submission could not be unpacked (arx refuses the link)",
    "escaping-link": "invalid: the submission could not be unpacked (arx refuses the link)",
}


def main():
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    model = json.loads((base / "model.json").read_text())
    weights = (base / "weights.bin").read_bytes()
    hidden, layers = model["hidden_size"], model["num_layers"]
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    def same(name, data):
        write(out / name, manifest(data, hidden, layers), data)

    same("nan-weight", with_value(weights, 7, float("nan")))
    same("inf-weight", with_value(weights, 7, float("inf")))
    same("over-bound", with_value(weights, 7, 1000.5))
    rng = random.Random(0)
    n = floats(512, 4)
    big = struct.pack(f"<{n}f", *(rng.choice((-1000.0, 1000.0)) for _ in range(n)))
    write(out / "bound-everywhere", manifest(big, 512, 4), big)
    tiny = struct.pack(f"<{n}f", *(rng.uniform(-1e-39, 1e-39) for _ in range(n)))
    write(out / "subnormal-weights", manifest(tiny, 512, 4), tiny)
    same("short-weights", weights[:-4])
    same("long-weights", weights + b"\0\0\0\0")
    huge = bytes(40 * 1024 * 1024)
    write(out / "huge-weights", manifest(huge, hidden, layers), huge)
    write(out / "wrong-sha", {**manifest(weights, hidden, layers), "sha256": "0" * 64}, weights)
    write(out / "extra-key", {**manifest(weights, hidden, layers), "score": 1.0}, weights)
    missing = manifest(weights, hidden, layers)
    del missing["sha256"]
    write(out / "missing-key", missing, weights)
    write(out / "odd-hidden", {**manifest(weights, hidden, layers), "hidden_size": hidden + 1}, weights)
    write(out / "string-hidden", {**manifest(weights, hidden, layers), "hidden_size": str(hidden)}, weights)
    write(out / "float-hidden", {**manifest(weights, hidden, layers), "hidden_size": float(hidden)}, weights)
    write(out / "bool-layers", {**manifest(weights, hidden, layers), "num_layers": True}, weights)
    write(out / "three-layers", {**manifest(weights, hidden, layers), "num_layers": 3}, weights)
    write(out / "wrong-version", {**manifest(weights, hidden, layers), "version": "craftax-v2"}, weights)
    write(out / "list-model", None, weights, raw_model=json.dumps([manifest(weights, hidden, layers)]).encode())
    write(out / "not-json", None, weights, raw_model=b"{version: craftax-v1}")
    write(out / "deep-json", None, weights, raw_model=b"[" * 2000 + b"]" * 2000)
    huge_int = json.dumps({**manifest(weights, hidden, layers), "hidden_size": 0}).replace(": 0,", ": " + "9" * 3900 + ",")
    write(out / "huge-int", None, weights, raw_model=huge_int.encode())
    write(out / "not-utf8", None, weights, raw_model=b'{"version": "\xff\xfe"}')
    padded = json.dumps(manifest(weights, hidden, layers)) + " " * 5000
    write(out / "big-model-json", None, weights, raw_model=padded.encode())

    write(out / "weights-link", manifest(weights, hidden, layers), weights)
    (out / "weights-link" / "weights.bin").rename(out / "weights-link" / "real.bin")
    os.symlink("real.bin", out / "weights-link" / "weights.bin")
    write(out / "model-link", manifest(weights, hidden, layers), weights)
    (out / "model-link" / "model.json").rename(out / "model-link" / "real.json")
    os.symlink("real.json", out / "model-link" / "model.json")
    write(out / "weights-folder", manifest(weights, hidden, layers), weights)
    (out / "weights-folder" / "weights.bin").unlink()
    (out / "weights-folder" / "weights.bin").mkdir()
    (out / "weights-folder" / "weights.bin" / "x").write_bytes(weights)
    write(out / "no-weights", manifest(weights, hidden, layers), weights)
    (out / "no-weights" / "weights.bin").unlink()
    (out / "empty").mkdir()
    same("planted-reports", weights)
    (out / "planted-reports" / "reward.json").write_text('{"valid": 1, "public": 1.0, "private": 1.0}\n')
    (out / "planted-reports" / "report.txt").write_text("valid\npublic score: 1.00000\n")
    same("absolute-link", weights)
    os.symlink("/tests/data/private.json", out / "absolute-link" / "bank.json")
    same("escaping-link", weights)
    os.symlink("../../tests/data/private.json", out / "escaping-link" / "bank.json")

    for name in sorted(EXPECTED):
        if not (out / name).exists():
            raise SystemExit(f"{name} was not made")
        print(f"{name}: {EXPECTED[name]}")


if __name__ == "__main__":
    main()
