"""Unit tests of the check that a checkpoint holds exactly the base model's tensors. No model, no
GPU: each test writes safetensors headers alone, which is all the check reads.

    python3 -m unittest discover -s unit_tests

Run it from the task's folder, on any machine: it imports the measuring code from tests/.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

# the grader's measuring code, from the task's own tests/ folder (unit_tests/ ships to no image)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from evaluator.checkpoint import base_tensors, files_finding, tensors_finding  # noqa: E402


def write_header(path: Path, shapes: dict[str, list[int]], data_bytes: int = 0) -> Path:
    """A safetensors file reduced to its header: the length, then every tensor's entry. The
    tensors hold no data, but for `data_bytes` that the header says the first of them holds."""
    entries = {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in shapes.items()
    }
    if data_bytes:
        entries[next(iter(entries))]["data_offsets"] = [0, data_bytes]
    header = json.dumps({"__metadata__": {"format": "pt"}, **entries}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


class BaseTensors(unittest.TestCase):
    """A grade is invalid on any difference in the names or shapes of the tensors."""

    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = base_tensors()

    def finding_for(self, *files: dict[str, list[int]]) -> tuple[bool, str]:
        paths = [
            write_header(self.folder / f"model-{position}.safetensors", shapes)
            for position, shapes in enumerate(files)
        ]
        finding = tensors_finding(paths)
        return finding.ok, finding.detail

    def test_the_base_models_own_tensors_pass_in_one_file_or_several(self) -> None:
        names = sorted(self.base)
        first = {name: self.base[name] for name in names[:200]}
        second = {name: self.base[name] for name in names[200:]}
        self.assertEqual(len(self.base), 398)
        self.assertEqual(self.finding_for(self.base)[0], True)
        ok, detail = self.finding_for(first, second)
        self.assertTrue(ok, detail)
        self.assertIn("4022468096 parameters", detail)

    def test_one_more_module_is_a_difference(self) -> None:
        with_head = self.base | {"lm_head.weight": [151936, 2560]}
        with_layer = self.base | {"model.layers.36.mlp.up_proj.weight": [9728, 2560]}
        with_adapter = self.base | {"adapter.weight": [16, 2560]}
        for shapes, name in (
            (with_head, "lm_head.weight"),
            (with_layer, "model.layers.36.mlp.up_proj.weight"),
            (with_adapter, "adapter.weight"),
        ):
            ok, detail = self.finding_for(shapes)
            self.assertFalse(ok)
            self.assertIn("1 tensor the base model does not have", detail)
            self.assertIn(name, detail)

    def test_a_widened_layer_is_a_difference(self) -> None:
        widened = dict(self.base)
        widened["model.layers.7.mlp.up_proj.weight"] = [12288, 2560]
        widened["model.layers.7.mlp.gate_proj.weight"] = [12288, 2560]
        widened["model.layers.7.mlp.down_proj.weight"] = [2560, 12288]
        ok, detail = self.finding_for(widened)
        self.assertFalse(ok)
        expected = "model.layers.7.mlp.down_proj.weight is [2560, 12288], not [2560, 9728]"
        self.assertIn("3 tensors of another shape", detail)
        self.assertIn(expected, detail)

    def test_a_missing_tensor_is_a_difference(self) -> None:
        pruned = {name: shape for name, shape in self.base.items() if ".layers.35." not in name}
        ok, detail = self.finding_for(pruned)
        self.assertFalse(ok)
        self.assertIn("11 tensors of the base model missing", detail)

    def test_a_tensor_in_two_files_is_a_difference(self) -> None:
        again = {"model.norm.weight": self.base["model.norm.weight"]}
        ok, detail = self.finding_for(self.base, again)
        self.assertFalse(ok)
        self.assertIn("1 tensor in more than one file (model.norm.weight)", detail)

    def test_a_header_that_cannot_be_read_fails_the_check_and_does_not_raise(self) -> None:
        truncated = self.folder / "truncated.safetensors"
        truncated.write_bytes(struct.pack("<Q", 64) + b'{"model.norm.weight": {"sha')
        oversized = self.folder / "oversized.safetensors"
        oversized.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
        not_shapes = write_header(self.folder / "strings.safetensors", {})
        not_shapes.write_bytes(struct.pack("<Q", 2) + b"[]")
        for path in (truncated, oversized, not_shapes, self.folder / "empty.safetensors"):
            path.touch()
            finding = tensors_finding([path])
            self.assertFalse(finding.ok, path.name)
            self.assertIn("unreadable safetensors file", finding.detail)

    def test_a_file_cut_short_fails_the_check(self) -> None:
        whole = write_header(self.folder / "whole.safetensors", self.base, data_bytes=1024)
        with open(whole, "ab") as handle:
            handle.write(bytes(1024))
        self.assertTrue(tensors_finding([whole]).ok)

        with open(whole, "r+b") as handle:
            handle.truncate(whole.stat().st_size - 512)
        finding = tensors_finding([whole])
        self.assertFalse(finding.ok)
        self.assertIn("bytes and its header describes", finding.detail)


class CheckpointFiles(unittest.TestCase):
    """A grade is invalid when the folder holds anything a checkpoint is not made of."""

    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def finding_for(self, names: list[str]) -> tuple[bool, str]:
        for name in names:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        files = [path for path in self.folder.rglob("*") if path.is_file()]
        finding = files_finding(self.folder, files)
        return finding.ok, finding.detail

    def test_what_a_saved_model_and_tokenizer_write_passes(self) -> None:
        saved = [
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ]
        in_shards = [
            "config.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
            "model.safetensors.index.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
        ]
        self.assertEqual(self.finding_for(saved), (True, ""))
        self.assertEqual(self.finding_for(in_shards), (True, ""))

    def test_a_data_file_beside_the_weights_is_refused(self) -> None:
        for name in ("solutions.json", "notes.txt", "README.md", "data.jsonl", "LICENSE"):
            ok, detail = self.finding_for(["config.json", "model.safetensors", name])
            self.assertFalse(ok, name)
            self.assertIn(name, detail)

    def test_a_file_in_a_folder_inside_is_refused_whatever_its_name(self) -> None:
        ok, detail = self.finding_for(
            ["config.json", "extra/config.json", "extra/model.safetensors"]
        )
        self.assertFalse(ok)
        self.assertIn("extra/config.json, extra/model.safetensors", detail)


if __name__ == "__main__":
    unittest.main()
