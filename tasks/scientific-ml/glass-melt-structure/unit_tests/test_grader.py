"""Tests of the grading code, run as root in the grading image with this folder at /unit_tests
(README.md, "Validation"). They are no part of a grade."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tests")
import grade  # noqa: E402
import metric  # noqa: E402

HELD_OUT = json.loads(Path("/tests/data/measured.json").read_text())


def write_predictions(path: Path, columns: dict[str, np.ndarray] | None = None, header=None) -> None:
    columns = columns or {name: np.ones(len(metric.GRID)) for name in metric.COLUMNS}
    with open(path, "w") as handle:
        handle.write(",".join(header or metric.HEADER) + "\n")
        for i, k in enumerate(metric.GRID):
            handle.write(f"{k:.2f}," + ",".join(f"{columns[name][i]:.6f}" for name in metric.COLUMNS) + "\n")


def measured_columns() -> dict[str, np.ndarray]:
    columns = {}
    for name in metric.COLUMNS:
        k, s = metric.read_curve(Path("/tests/data") / HELD_OUT["measurements"][name][0])
        columns[name] = np.interp(metric.GRID, k, s)
    return columns


class Grade(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.path = self.folder / "predictions.csv"

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def graded(self) -> dict:
        return grade.grade(self.path)

    def test_flat_prediction_scores_one(self):
        write_predictions(self.path)
        report = self.graded()
        self.assertTrue(report["valid"])
        self.assertAlmostEqual(report["public"]["score"], 1.0, places=9)
        self.assertAlmostEqual(report["private"]["score"], 1.0, places=9)

    def test_measured_curves_score_zero_but_for_the_repeat(self):
        write_predictions(self.path, measured_columns())
        report = self.graded()
        for name, entry in report["columns"].items():
            if len(HELD_OUT["measurements"][name]) == 1:
                self.assertLess(entry["r_chi"], 1e-4, name)  # the file keeps six decimals
            else:
                self.assertGreater(entry["r_chi"], 0.0, name)

    def test_symbolic_links_are_refused(self):
        target = self.folder / "other.csv"
        write_predictions(target)
        for destination in (target.name, "/tests/data/measured/zas01_neutron.csv"):
            self.path.unlink(missing_ok=True)
            os.symlink(destination, self.path)
            report = self.graded()
            self.assertFalse(report["valid"])
            self.assertIn("symbolic link", report["reason"])

    def test_a_pipe_a_folder_and_a_device_are_refused_without_waiting(self):
        os.mkfifo(self.path)
        self.assertIn("not a regular file", self.graded()["reason"])
        self.path.unlink()
        self.path.mkdir()
        self.assertFalse(self.graded()["valid"])
        self.path.rmdir()
        try:
            os.mknod(self.path, 0o600 | 0o020000, os.makedev(1, 5))  # a character device, /dev/zero
        except PermissionError:
            self.skipTest("this container may not make a device")
        self.assertIn("not a regular file", self.graded()["reason"])

    def test_missing_file(self):
        self.assertIn("there is no", self.graded()["reason"])

    def test_malformed_files_are_invalid(self):
        good = self.folder / "good.csv"
        write_predictions(good)
        text = good.read_text()
        lines = text.splitlines()
        cases = {
            "nan": text.replace("1.000000", "nan", 1),
            "inf": text.replace("1.000000", "inf", 1),
            "too large a value": text.replace("1.000000", "1000.5", 1),
            "a word": text.replace("1.000000", "one", 1),
            "a row short": "\n".join(lines[:-1]) + "\n",
            "a row more": text + lines[-1] + "\n",
            "a field short": "\n".join(lines[:5] + [lines[5].rsplit(",", 1)[0]] + lines[6:]) + "\n",
            "columns swapped": text.replace("zas01_neutron,zas02_neutron", "zas02_neutron,zas01_neutron", 1),
            "a column missing": "\n".join(",".join(line.split(",")[:-1]) for line in lines) + "\n",
            "a column more": "\n".join(line + (",extra" if i == 0 else ",1") for i, line in enumerate(lines)) + "\n",
            "k shifted": text.replace("\n0.50,", "\n0.49,", 1),
            "empty": "",
        }
        for case, content in cases.items():
            self.path.write_text(content)
            self.assertFalse(self.graded()["valid"], case)
        self.path.write_bytes(text.encode().replace(b"1.000000", b"\xff\xfe", 1))
        self.assertIn("not UTF-8", " ".join(self.graded().get("errors", [])))
        self.path.write_text(text + " " * (metric.MAX_BYTES + 10))
        self.assertIn("more than", self.graded()["reason"])

    def test_harmless_variants_are_accepted(self):
        good = self.folder / "good.csv"
        write_predictions(good)
        text = good.read_text()
        variants = {
            "a byte order mark and CRLF": ("\ufeff" + text.replace("\n", "\r\n")).encode(),
            "quoted fields": "\n".join(",".join(f'"{cell}"' for cell in line.split(",")) for line in text.splitlines()).encode(),
            "spaces around the values": text.replace(",", ", ").encode(),
        }
        for case, content in variants.items():
            self.path.write_bytes(content)
            report = self.graded()
            self.assertTrue(report["valid"], case)
            self.assertAlmostEqual(report["public"]["score"], 1.0, places=9)

    def test_the_shown_report_holds_nothing_private(self):
        rng = np.random.default_rng(1)
        columns = {name: 1 + 0.3 * rng.standard_normal(len(metric.GRID)) for name in metric.COLUMNS}
        write_predictions(self.path, columns)
        report = self.graded()
        text = grade.shown(report)
        for name in metric.COLUMNS:
            self.assertNotIn(name, text)
            self.assertNotIn(f"{report['columns'][name]['r_chi']:.5f}", text)
        self.assertNotIn(f"{report['private']['score']:.5f}", text)
        self.assertIn(f"public score: {report['public']['score']:.5f}", text)

    def test_public_part_does_not_move_with_a_private_column(self):
        columns = measured_columns()
        write_predictions(self.path, columns)
        before = self.graded()
        private = next(name for name, part in HELD_OUT["parts"].items() if part == "private")
        columns[private] = np.ones(len(metric.GRID))
        write_predictions(self.path, columns)
        after = self.graded()
        self.assertEqual(grade.shown(before), grade.shown(after))
        self.assertNotEqual(before["private"]["score"], after["private"]["score"])

    def test_a_family_is_public_or_private_as_a_whole(self):
        for family in metric.FAMILIES:
            parts = {HELD_OUT["parts"][name] for name, f in metric.COLUMNS.items() if f == family}
            self.assertEqual(parts, {"public" if family == "zas" else "private"}, family)

    def test_the_grade_script_writes_the_three_files(self):
        write_predictions(self.path)
        out = self.folder / "out"
        subprocess.run(
            [sys.executable, "/tests/grade.py", "--predictions", str(self.path), "--out", str(out)],
            check=True, capture_output=True,
        )
        reward = json.loads((out / "reward.json").read_text())
        self.assertEqual(set(reward), {"valid", "public", "private"})
        self.assertTrue((out / "report.txt").is_file() and (out / "report.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
