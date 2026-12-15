"""Declaring and loading the MTP head.

`mtp_head/manifest.json` says which head the decoder runs:

    {"version": 1, "source": "pinned"}

uses the head shipped inside the backbone checkpoint (`mtp.*` tensors), and

    {"version": 1, "source": "in_branch", "path": "head.safetensors",
     "sha256": "<digest>", "bytes": <total bytes>, "note": "..."}

uses a replacement head stored under `mtp_head/`. `path` is a file or a
directory (relative, inside `mtp_head/`, no symlinks); `sha256` is the file's
SHA-256 for a file, or the TREE DIGEST for a directory; `bytes` is the byte
total of the same file set. Both are required and must match what is on disk,
and the total may not exceed `MAX_HEAD_BYTES`.

TREE DIGEST RULE: SHA-256 over the concatenation, in byte-sorted relative-path
order, of `"<hex file sha256>  <relative path>\n"` for every regular file in
the directory except a top-level `README.md`. Equivalent shell, run inside the
directory:

    find . -type f ! -name README.md | sed 's|^\\./||' | LC_ALL=C sort \\
      | while read -r f; do printf '%s  %s\\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$f"; done \\
      | sha256sum

Tensor names inside a replacement head may be bare (`fc.weight`, ...) or
carry the `mtp.` prefix; the same 15 tensors with the same shapes are
required. A head only proposes tokens, so a different head changes speed,
never outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

from .head import MTPHead, read_checkpoint_head_tensors, read_safetensors_dir
from .model import TargetModel

MANIFEST_VERSION = 1
MAX_HEAD_BYTES = 1 << 30  # 1 GiB
HEAD_DIR_NAME = "mtp_head"
MANIFEST_NAME = "manifest.json"


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class HeadProvenance:
    source: str          # "pinned" | "in_branch"
    sha256: str          # file/tree digest of what was loaded
    bytes: int
    path: str | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(directory: Path) -> tuple[str, int]:
    """(digest, total_bytes) per the TREE DIGEST RULE above."""
    files = []
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise ManifestError(f"symlink inside head directory: {p}")
        if p.is_file():
            rel = p.relative_to(directory).as_posix()
            if rel == "README.md":
                continue
            files.append((rel, p))
    files.sort(key=lambda t: t[0].encode())
    h = hashlib.sha256()
    total = 0
    for rel, p in files:
        h.update(f"{sha256_file(p)}  {rel}\n".encode())
        total += p.stat().st_size
    return h.hexdigest(), total


def _validate_rel_path(path: str) -> None:
    if not path or os.path.isabs(path) or "\\" in path:
        raise ManifestError(f"manifest path must be a relative POSIX path: {path!r}")
    parts = Path(path).parts
    if any(part in ("..", "") for part in parts):
        raise ManifestError(f"manifest path may not contain '..': {path!r}")


def read_manifest(app_root: str | os.PathLike) -> dict:
    path = Path(app_root) / HEAD_DIR_NAME / MANIFEST_NAME
    if not path.is_file():
        # No declaration at all = the pinned head.
        return {"version": MANIFEST_VERSION, "source": "pinned"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: manifest must be a JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise ManifestError(f"{path}: unsupported manifest version {data.get('version')!r}")
    if data.get("source") not in ("pinned", "in_branch"):
        raise ManifestError(f"{path}: source must be 'pinned' or 'in_branch'")
    return data


def _raw_bytes(t) -> bytes:
    """The tensor's storage bytes, exactly as safetensors would store them
    (little-endian, row-major), so digests of the pinned head match digests
    taken over the checkpoint shards."""
    import torch

    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return t.numpy().tobytes()


def checkpoint_head_digest(tensors: dict) -> tuple[str, int]:
    """(digest, total_bytes) of the pinned head: the TREE DIGEST RULE applied
    to the 15 raw tensors with their bare names, so a pinned run's provenance
    is a stable number that can be recomputed from the checkpoint alone."""
    h = hashlib.sha256()
    total = 0
    for name in sorted(tensors):
        raw = _raw_bytes(tensors[name])
        h.update(f"{hashlib.sha256(raw).hexdigest()}  {name}\n".encode())
        total += len(raw)
    return h.hexdigest(), total


def resolve_head(target: TargetModel, app_root: str | os.PathLike) -> tuple[MTPHead, HeadProvenance]:
    """Build the head the manifest declares and report what was loaded."""
    manifest = read_manifest(app_root)
    if manifest["source"] == "pinned":
        tensors = read_checkpoint_head_tensors(target.model_dir)
        digest, total = checkpoint_head_digest(tensors)
        head = MTPHead.from_tensors(target, tensors)
        return head, HeadProvenance(source="pinned", sha256=digest, bytes=total, note=manifest.get("note"))

    # in_branch
    for key in ("path", "sha256", "bytes"):
        if key not in manifest:
            raise ManifestError(f"in_branch manifest requires '{key}'")
    rel = str(manifest["path"])
    _validate_rel_path(rel)
    head_dir = (Path(app_root) / HEAD_DIR_NAME).resolve()
    path = (head_dir / rel)
    if path.is_symlink():
        raise ManifestError(f"manifest path is a symlink: {rel}")
    path = path.resolve()
    if head_dir not in path.parents and path != head_dir:
        raise ManifestError(f"manifest path escapes {HEAD_DIR_NAME}/: {rel}")
    if path.is_file():
        digest, total = sha256_file(path), path.stat().st_size
        tensors = _read_one(path)
    elif path.is_dir():
        digest, total = tree_digest(path)
        tensors = read_safetensors_dir(path)
    else:
        raise ManifestError(f"manifest path does not exist: {rel}")
    if total > MAX_HEAD_BYTES:
        raise ManifestError(f"declared head is {total} bytes, above the {MAX_HEAD_BYTES}-byte cap")
    if int(manifest["bytes"]) != total:
        raise ManifestError(f"manifest bytes {manifest['bytes']} != on-disk {total}")
    if str(manifest["sha256"]).lower() != digest:
        raise ManifestError(f"manifest sha256 {manifest['sha256']} != on-disk {digest}")
    head = MTPHead.from_tensors(target, tensors)
    return head, HeadProvenance(source="in_branch", sha256=digest, bytes=total, path=rel, note=manifest.get("note"))


def _read_one(path: Path) -> dict:
    from safetensors import safe_open

    from .head import CHECKPOINT_PREFIX

    out = {}
    with safe_open(path, framework="pt", device="cpu") as fh:
        for name in fh.keys():
            bare = name[len(CHECKPOINT_PREFIX):] if name.startswith(CHECKPOINT_PREFIX) else name
            out[bare] = fh.get_tensor(name)
    return out
