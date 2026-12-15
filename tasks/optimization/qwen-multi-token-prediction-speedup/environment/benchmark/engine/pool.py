"""A prompt pool: a FIXED set of prompts with precomputed goldens (the pristine
runtime's serial trajectory + per-step top-k), decoded in full on every measurement.

No salted draw: a pool is the same prompts every time, and the instruction states the
pool size, genres, window and offered depth. A grade has two pools, a public one
and a private one, and both stay verifier-side so a submission cannot ship the
answers. measure.py reads a pool from the folder it is given. goldens.py makes and
checks the goldens of the pool `AR_POOL_DIR` names.

Layout:
    <pool>/pool.jsonl                 [{"name", "prompt"}, ...]
    <pool>/goldens/<name>.json        goldens.py output
    <pool>/manifest.json              hashes of everything above (a graded pool)
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

POOL_DIR = Path(os.environ.get("AR_POOL_DIR", Path(__file__).resolve().parents[1] / "pool"))
POOL_FILE = POOL_DIR / "pool.jsonl"
GOLDEN_DIR = POOL_DIR / "goldens"


@dataclass(frozen=True)
class PoolPrompt:
    name: str
    prompt: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


def load_pool(path: Path = POOL_FILE) -> list[PoolPrompt]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [PoolPrompt(name=r["name"], prompt=r["prompt"]) for r in rows]
    names = [p.name for p in prompts]
    if len(set(names)) != len(names):
        raise ValueError("pool prompt names must be unique")
    return prompts


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.json"


def load_golden(name: str) -> dict:
    data = json.loads(golden_path(name).read_text(encoding="utf-8"))
    for key in ("seed", "tokens", "topk_ids", "topk_values", "prompt_sha256"):
        if key not in data:
            raise ValueError(f"golden {name} is missing {key!r}")
    if len(data["tokens"]) != len(data["topk_ids"]) or len(data["tokens"]) != len(data["topk_values"]):
        raise ValueError(f"golden {name} lengths are inconsistent")
    return data


def manifest_sha256(pool_dir: Path = POOL_DIR) -> str | None:
    p = pool_dir / "manifest.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text()).get("sha256")
