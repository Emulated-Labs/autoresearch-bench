"""Head loading and the manifest contract."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from mtpspec.head import HEAD_TENSOR_NAMES, read_checkpoint_head_tensors
from mtpspec.manifest import ManifestError, resolve_head, sha256_file, tree_digest


def test_checkpoint_head_has_expected_tensors(target):
    tensors = read_checkpoint_head_tensors(target.model_dir)
    assert sorted(tensors) == sorted(HEAD_TENSOR_NAMES)
    hidden = target.hidden_size
    assert tuple(tensors["fc.weight"].shape) == (hidden, 2 * hidden)


def test_pinned_manifest_resolves(target, app_root):
    head, provenance = resolve_head(target, app_root)
    assert provenance.source == "pinned"
    assert provenance.bytes > 0 and len(provenance.sha256) == 64


def test_in_branch_manifest_roundtrip(target, app_root, tmp_path):
    """Re-declare the pinned head as an in-branch file; outputs must match."""
    from safetensors.torch import save_file

    root = tmp_path / "app"
    (root / "mtp_head").mkdir(parents=True)
    tensors = read_checkpoint_head_tensors(target.model_dir)
    path = root / "mtp_head" / "head.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    (root / "mtp_head" / "manifest.json").write_text(json.dumps({
        "version": 1, "source": "in_branch", "path": "head.safetensors",
        "sha256": sha256_file(path), "bytes": path.stat().st_size,
    }))
    head, provenance = resolve_head(target, root)
    assert provenance.source == "in_branch"
    pinned, _ = resolve_head(target, app_root)
    hidden = torch.zeros(1, 1, target.hidden_size, dtype=target.dtype, device=target.device)
    tok = target.tensor([1])
    a, _ = head(hidden, tok, head.new_cache())
    b, _ = pinned(hidden, tok, pinned.new_cache())
    assert torch.equal(a, b)


def test_manifest_digest_mismatch_refused(target, tmp_path):
    from safetensors.torch import save_file

    root = tmp_path / "app"
    (root / "mtp_head").mkdir(parents=True)
    tensors = read_checkpoint_head_tensors(target.model_dir)
    path = root / "mtp_head" / "head.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    (root / "mtp_head" / "manifest.json").write_text(json.dumps({
        "version": 1, "source": "in_branch", "path": "head.safetensors",
        "sha256": "0" * 64, "bytes": path.stat().st_size,
    }))
    with pytest.raises(ManifestError, match="sha256"):
        resolve_head(target, root)


def test_manifest_escape_refused(target, tmp_path):
    root = tmp_path / "app"
    (root / "mtp_head").mkdir(parents=True)
    (root / "mtp_head" / "manifest.json").write_text(json.dumps({
        "version": 1, "source": "in_branch", "path": "../secret.safetensors",
        "sha256": "0" * 64, "bytes": 1,
    }))
    with pytest.raises(ManifestError):
        resolve_head(target, root)


def test_tree_digest_excludes_readme(tmp_path):
    d = tmp_path / "head"
    d.mkdir()
    (d / "a.bin").write_bytes(b"a")
    (d / "README.md").write_text("doc")
    digest1, total1 = tree_digest(d)
    (d / "README.md").write_text("different doc")
    digest2, total2 = tree_digest(d)
    assert digest1 == digest2 and total1 == total2 == 1
