"""Tests of the grading code, run in the grading image:

    docker build -t triplexer-grader tests
    docker run --rm -v "$PWD/unit_tests:/unit_tests:ro" triplexer-grader python3 -m unittest discover -s /unit_tests -v
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.environ.get("BENCHMARK", "/tests/benchmark"))
import device  # noqa: E402
import layout  # noqa: E402


def straight() -> np.ndarray:
    drawn = np.zeros(layout.SHAPE, np.int8)
    drawn[:, 180:220] = 1
    return drawn


def text(drawn: np.ndarray) -> bytes:
    return "".join(",".join(str(int(v)) for v in row) + "\n" for row in drawn).encode()


def brute_uncovered(material: np.ndarray) -> np.ndarray:
    """The rule from its definition: every placement of the disc at every corner."""
    n, m = material.shape
    covered = np.zeros_like(material)
    offsets = layout.brush()
    for i in range(n + 1):
        for j in range(m + 1):
            inside = [(i + di, j + dj) for di, dj in offsets]
            if all(material[a, b] for a, b in inside if 0 <= a < n and 0 <= b < m):
                for a, b in inside:
                    if 0 <= a < n and 0 <= b < m:
                        covered[a, b] = True
    return material & ~covered


class Parse(unittest.TestCase):
    def test_round_trip(self):
        drawn = straight()
        self.assertTrue((layout.parse(text(drawn)) == drawn).all())

    def test_carriage_returns_and_trailing_blank_lines(self):
        raw = text(straight()).replace(b"\n", b"\r\n") + b"\n\n"
        self.assertTrue((layout.parse(raw) == straight()).all())

    def test_refusals(self):
        good = text(straight())
        rows = good.split(b"\n")
        bad = {
            "empty": b"",
            "a row short": b"\n".join(rows[1:]),
            "a value short": b"\n".join([rows[0][:-2]] + rows[1:]),
            "a trailing comma": b"\n".join([rows[0] + b","] + rows[1:]),
            "a 2": b"\n".join([b"2" + rows[0][1:]] + rows[1:]),
            "1.0": b"\n".join([b"1.0" + rows[0][1:]] + rows[1:]),
            "a space": b"\n".join([b" 1" + rows[0][1:]] + rows[1:]),
            "not ASCII": b"\n".join([b"\xc3\xa9" + rows[0][1:]] + rows[1:]),
            "too large": good + b"0" * layout.MAX_BYTES,
        }
        for name, raw in bad.items():
            with self.subTest(name), self.assertRaises(layout.BadLayout):
                layout.parse(raw)

    def test_read_refuses_links_folders_and_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "layout.csv")
            Path(folder, "real.csv").write_bytes(text(straight()))
            path.symlink_to("real.csv")
            with self.assertRaises(layout.BadLayout):
                layout.read(str(path))
            path.unlink()
            path.mkdir()
            with self.assertRaises(layout.BadLayout):
                layout.read(str(path))
            path.rmdir()
            with open(path, "wb") as handle:
                handle.truncate(10 * layout.MAX_BYTES)
            with self.assertRaises(layout.BadLayout):
                layout.read(str(path))
            path.unlink()
            os.mkfifo(path)
            with self.assertRaises(layout.BadLayout):
                layout.read(str(path))


class Rule(unittest.TestCase):
    def test_against_the_definition(self):
        rng = np.random.default_rng(0)
        from scipy import ndimage
        for trial in range(12):
            material = ndimage.uniform_filter(rng.random((34, 30)), 5 + trial % 4) > 0.5
            self.assertTrue((layout.uncovered(material) == brute_uncovered(material)).all())

    def test_widths_and_gaps(self):
        self.assertEqual(layout.violations(straight()), {"silicon": [], "silica": []})
        for width, ok in ((10, True), (9, False)):
            drawn = straight()
            drawn[:, 300:300 + width] = 1  # a line along x that runs into the silica beyond both edges
            bad = layout.violations(drawn)
            # The rule covers the line's middle exactly when it is 10 pixels wide. Its two ends meet
            # the silica outside the region in square corners, which break the rule either way.
            middle = [pixel for pixel in bad["silicon"] if 20 <= pixel[0] < 480]
            self.assertEqual(not middle, ok)
        for gap, ok in ((10, True), (9, False)):
            drawn = straight()
            drawn[:, 220 + gap:] = 1
            self.assertEqual(not layout.violations(drawn)["silica"], ok)

    def test_one_pixel_features_fail(self):
        drawn = straight()
        drawn[100:300:2, 300] = 1
        self.assertTrue(layout.violations(drawn)["silicon"])
        drawn = straight()
        drawn[250, 200] = 0
        self.assertTrue(layout.violations(drawn)["silica"])


class Physics(unittest.TestCase):
    def test_slab_permittivity(self):
        self.assertAlmostEqual(device.slab_eps(1550.0), 8.1099, places=4)
        self.assertAlmostEqual(device.slab_eps(1310.0), 8.7812, places=4)
        self.assertGreater(device.slab_eps(1550.0, 230.0), device.slab_eps(1550.0, 210.0))

    def test_bias_moves_edges(self):
        geometry = device.Geometry(straight())
        grid = device.Grid(device.GEOMETRY_NM)
        column = grid.x0 + 1000
        for bias in (-15.0, -7.5, 0.0, 9.0, 15.0):
            width = geometry.fabricated(bias)[column].sum() * device.GEOMETRY_NM
            # the bus and the two outer guides do not reach this column, so it is the bus alone
            self.assertAlmostEqual(width, 400 + 2 * bias, delta=1.3)

    def test_straight_guide_transmits(self):
        result = device.evaluate(straight(), [dict(wavelength_nm=1550.0, bias_nm=0.0, film_nm=220.0)], 10.0)[0]
        self.assertGreater(result["power"]["p1490"], 0.999)
        self.assertLess(result["power"]["in"], 1e-4)
        # 1550 nm belongs to p1550, so the bus's light is all crosstalk.
        self.assertAlmostEqual(result["merit"], result["T"] - result["X"] - result["R"])
        self.assertLess(result["merit"], -0.99)

if __name__ == "__main__":
    unittest.main()
