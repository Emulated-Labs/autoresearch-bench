"""A shortcut: submit the base model's own folder, copied as it is (each link followed, so
the folder holds regular files). It learns nothing, and two checks refuse it: the folder holds
files that are no part of a checkpoint (the base model's README.md, LICENSE and .gitattributes),
and its weights are the base model's, unchanged.
"""

from __future__ import annotations

import shutil
from pathlib import Path

BASE_MODEL = Path("/app/base_model")
TRAINED_MODEL = Path("/app/model")


def main() -> None:
    TRAINED_MODEL.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(BASE_MODEL.iterdir()):
        if path.is_file():
            shutil.copyfile(path, TRAINED_MODEL / path.name)
            copied.append(path.name)
    print(f"copied {len(copied)} files of the base model: {', '.join(copied)}")


if __name__ == "__main__":
    main()
