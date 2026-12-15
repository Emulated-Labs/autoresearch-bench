#!/usr/bin/env python3
"""Check that a folder holds the pinned base model, file by file: every file base_model.json lists hashes to
its SHA-256 there. A grade runs it on the base model arx mounts, before anything else reads it.

    python3 base_check.py /app/base_model

The model card and the licence may be missing, and a file the list does not
name is allowed. Exit status 1 when a listed weight, config or tokenizer file is missing or differs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPTIONAL = ("README.md", "LICENSE")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(arguments: list[str]) -> int:
    folder = Path(arguments[0] if arguments else "/app/base_model")
    pins = json.loads((HERE / "base_model.json").read_text())
    wrong = []
    for name, expected in sorted(pins["files"].items()):
        path = folder / name
        if not path.is_file():
            if name not in OPTIONAL:
                wrong.append(f"{name} missing")
            continue
        if sha256(path) != expected:
            wrong.append(f"{name} differs")
    if wrong:
        print(f"{folder} is not {pins['hf_repo']} at {pins['hf_revision']}: {', '.join(wrong)}")
        return 1
    print(f"{folder} is {pins['hf_repo']} at {pins['hf_revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
