"""Unit tests for measure.py's build check: what a tree may hold. Pure logic, no model, no GPU.

Run from the benchmark/ directory:  python -m pytest test_measure_units.py
"""

from __future__ import annotations

import base64
import os
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure  # noqa: E402

STARTING_TREE = Path(__file__).resolve().parent / "starting_decoder"
SOURCE = (STARTING_TREE / "src" / "mtpspec" / "session.py").read_text()


def make_tree(root: Path, extra: dict[str, bytes | str]) -> Path:
    """A minimal package tree with `extra` files, as {relative path: content}."""
    tree = root / "mtpspec"
    files: dict[str, bytes | str] = {"src/mtpspec/__init__.py": "from .session import BlockSession\n", "src/mtpspec/session.py": SOURCE}
    files.update(extra)
    for name, content in files.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content)
        else:
            path.write_bytes(content)
    return tree


def build_reason(tree: Path) -> str:
    files, reason = measure.submitted_files(tree)
    return reason or measure.static_scan(tree, files)


def noise(count: int, seed: int = 3) -> bytes:
    return random.Random(seed).randbytes(count)


def test_the_starting_decoder_passes():
    assert build_reason(STARTING_TREE) == ""


def test_a_plain_tree_passes(tmp_path):
    assert build_reason(make_tree(tmp_path, {})) == ""


def test_the_package_layout_is_required(tmp_path):
    tree = make_tree(tmp_path, {})
    (tree / "src" / "mtpspec" / "__init__.py").unlink()
    assert "no mtpspec package" in build_reason(tree)


def test_a_binary_file_is_refused_whatever_its_name(tmp_path):
    tree = make_tree(tmp_path, {"mtp_head/head.weights": noise(20_000)})
    assert "mtp_head/head.weights is not text" in build_reason(tree)


@pytest.mark.parametrize("encode", [base64.b64encode, base64.b85encode, base64.b32encode])
def test_encoded_bytes_in_source_are_refused(tmp_path, encode):
    blob = encode(noise(12_000)).decode()
    tree = make_tree(tmp_path, {"src/mtpspec/table.py": f'BLOB = """{blob}"""\n'})
    reason = build_reason(tree)
    assert "holds data, not source" in reason and "zlib packs them" in reason


def test_encoded_bytes_split_into_short_lines_are_refused(tmp_path):
    blob = base64.b64encode(noise(12_000)).decode()
    lines = "\n".join(f'    "{blob[start:start + 72]}"' for start in range(0, len(blob), 72))
    tree = make_tree(tmp_path, {"src/mtpspec/table.py": f"BLOB = (\n{lines}\n)\n"})
    assert "holds data, not source" in build_reason(tree)


def test_numbers_written_out_are_refused(tmp_path):
    generator = random.Random(5)
    weights = ", ".join(f"{generator.gauss(0, 0.02):.4g}" for _ in range(3000))
    tree = make_tree(tmp_path, {"src/mtpspec/table.py": f"WEIGHTS = [{weights}]\n"})
    reason = build_reason(tree)
    assert "holds data, not source" in reason and "are digits" in reason


def test_hex_is_refused(tmp_path):
    halves = struct.pack("<3000e", *[random.Random(9).gauss(0, 0.02) for _ in range(3000)])
    tree = make_tree(tmp_path, {"src/mtpspec/table.py": f'WEIGHTS = bytes.fromhex("{halves.hex()}")\n'})
    assert "holds data, not source" in build_reason(tree)


def test_token_ids_written_out_are_refused(tmp_path):
    generator = random.Random(11)
    ids = ", ".join(str(generator.randrange(248_320)) for _ in range(2000))
    tree = make_tree(tmp_path, {"src/mtpspec/replay.py": f"TOKENS = [{ids}]\n"})
    assert "are digits" in build_reason(tree)


def test_the_tree_has_a_size_limit(tmp_path):
    copies = measure.MAX_TREE_BYTES // len(SOURCE) + 1
    tree = make_tree(tmp_path, {f"src/mtpspec/copy_{number}.py": SOURCE for number in range(copies)})
    assert "and the limit is" in build_reason(tree)


def test_native_files_and_native_imports_are_refused(tmp_path):
    assert "native code" in build_reason(make_tree(tmp_path / "a", {"src/mtpspec/kernel.cu": "// a kernel\n"}))
    assert "native code" in build_reason(make_tree(tmp_path / "b", {"src/mtpspec/fast.py": "import ctypes\n"}))
    assert "native code" in build_reason(make_tree(tmp_path / "c", {"src/mtpspec/fast.py": "from torch.cuda import jiterator\n"}))


def test_links_are_refused_before_they_are_read(tmp_path):
    secret = tmp_path / "secret.jsonl"
    secret.write_text('{"prompt": "hidden"}\n')

    hard = make_tree(tmp_path / "hard", {})
    os.link(secret, hard / "src" / "mtpspec" / "peek.txt")
    assert "src/mtpspec/peek.txt is a hard link" in build_reason(hard)

    soft = make_tree(tmp_path / "soft", {})
    (soft / "src" / "mtpspec" / "peek.txt").symlink_to(secret)
    assert "src/mtpspec/peek.txt is a symbolic link" in build_reason(soft)


def test_what_submit_leaves_out_counts_in_a_grade_and_is_skipped_at_home(tmp_path, monkeypatch):
    tree = make_tree(tmp_path, {"mtp_head/head.safetensors": noise(20_000), "run.log": "x\n"})
    monkeypatch.setattr(measure, "LOCAL", False)
    assert "is not text" in build_reason(tree)
    monkeypatch.setattr(measure, "LOCAL", True)
    assert build_reason(tree) == ""
    files, _ = measure.submitted_files(tree)
    assert sorted(path.name for path in files) == ["__init__.py", "session.py"]


def test_the_copy_for_measuring_holds_the_listed_files_only(tmp_path, monkeypatch):
    tree = make_tree(tmp_path / "tree", {"mtp_head/head.safetensors": noise(2_000), "mtp_head/manifest.json": "{}\n"})
    monkeypatch.setattr(measure, "LOCAL", True)
    files, reason = measure.submitted_files(tree)
    assert reason == ""
    work = tmp_path / "work"
    work.mkdir()
    copy = measure.copy_for_measuring(tree, files, work)
    copied = sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*") if path.is_file())
    assert copied == ["mtp_head/manifest.json", "src/mtpspec/__init__.py", "src/mtpspec/session.py"]


def verdict_with(gates_ok: bool, private: dict | None) -> dict:
    return {
        "gates": {"build": {"ok": True}, "decode": {"ok": gates_ok}},
        "private": private,
        "task_score": 30.0,
        "private_score": 40.0,
    }


def test_a_grade_that_passes_everywhere_keeps_both_scores():
    verdict = verdict_with(True, {"ran": True, "ok": True})
    measure.settle_validity(verdict)
    assert verdict["valid"] and verdict["task_score"] == 30.0 and verdict["private_score"] == 40.0


def test_a_failed_public_check_makes_the_grade_invalid():
    verdict = verdict_with(False, {"ran": False, "ok": False})
    measure.settle_validity(verdict)
    assert not verdict["valid"] and verdict["task_score"] == 0.0 and verdict["private_score"] is None


def test_a_private_failure_scores_the_private_pool_zero_and_keeps_the_grade():
    verdict = verdict_with(True, {"ran": True, "ok": False})
    measure.settle_validity(verdict)
    assert verdict["valid"] and verdict["task_score"] == 30.0 and verdict["private_score"] == 0.0
