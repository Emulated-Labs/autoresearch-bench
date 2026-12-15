"""Tests of the grader, run as root in the grading image (README.md, "Tests of the grader"):

    docker run --rm -v "$task/unit_tests:/unit_tests:ro" <grading image> python3 -m unittest discover -s /unit_tests -v

They make their own policies, check that every malformed one is refused with its reason before
anything is played, that what goes wrong on the private bank is shown as a valid grade (private 0),
that an evaluation past its limit is killed, and that two evaluations of one policy agree.
"""

import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "/tests")
sys.path.insert(0, "/tests/evaluator")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import grade  # noqa: E402
import make_attempts  # noqa: E402

HIDDEN, LAYERS = 32, 1


def small_policy(folder: Path, seed: int = 0) -> Path:
    """A valid policy of the smallest size, with random weights."""
    rng = random.Random(seed)
    count = make_attempts.size(HIDDEN, LAYERS)
    weights = struct.pack(f"<{count}f", *(rng.uniform(-0.05, 0.05) for _ in range(count)))
    make_attempts.write(folder, make_attempts.manifest(weights, HIDDEN, LAYERS), weights)
    return folder


class Refusals(unittest.TestCase):
    """Every malformed folder is refused with a reason, and nothing is played."""

    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.mkdtemp())
        valid = small_policy(cls.work / "valid")
        make_attempts.main(cls.work / "attempts", valid)

    def grade_without_playing(self, folder: Path) -> dict:
        with mock.patch.object(grade, "play", side_effect=AssertionError("played")):
            return grade.grade(folder)

    def test_refused(self):
        refused = [
            "no-model", "no-weights", "weights-link", "absolute-link", "weights-folder", "model-too-large",
            "weights-too-large", "model-not-json", "model-nested", "model-extra-key", "model-missing-key",
            "hidden-bool", "hidden-float", "hidden-string", "hidden-1024", "layers-3", "version-wrong",
            "model-nan-literal", "weights-short", "weights-long", "sha-mismatch", "weight-nan", "weight-inf",
            "weight-1e5",
        ]
        for name in refused:
            with self.subTest(name):
                report = self.grade_without_playing(self.work / "attempts" / name)
                self.assertFalse(report["valid"])
                self.assertTrue(report["reason"])
                self.assertTrue(grade.shown(report).startswith("invalid: "))

    def test_missing_folder(self):
        report = self.grade_without_playing(self.work / "nothing-here")
        self.assertFalse(report["valid"])

    def test_folder_link(self):
        os.symlink(self.work / "valid", self.work / "folder-link")
        report = self.grade_without_playing(self.work / "folder-link")
        self.assertFalse(report["valid"])

    def test_accepted(self):
        for name in ("weights-at-bound-largest", "weights-subnormal-largest", "weights-zero-largest", "extra-files"):
            with self.subTest(name):
                with mock.patch.object(grade, "play", return_value={"score": 0.0, "strata": {}, "episodes": 1, "steps": 1}):
                    self.assertTrue(grade.grade(self.work / "attempts" / name)["valid"])


class PrivateFailures(unittest.TestCase):
    """What goes wrong on the private bank is a valid grade with a private score of 0, shown to the
    agent exactly as a grade whose private evaluation passed."""

    def run_with_private(self, private_result: dict) -> dict:
        real_play = grade.play

        def play(policy, bank, seconds):
            if bank == grade.BANKS["private"]:
                return private_result
            return real_play(policy, bank, seconds)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(grade, "play", side_effect=play):
            return grade.grade(small_policy(Path(folder) / "policy"))

    def assert_scored_zero(self, report: dict) -> None:
        self.assertTrue(report["valid"])
        self.assertEqual(report["private"]["score"], 0.0)
        self.assertTrue(report["private_failure"])
        passed = {**report, "private": {"score": 0.5}}
        del passed["private_failure"]
        self.assertEqual(grade.shown(report), grade.shown(passed))
        self.assertNotIn("private", grade.shown(report))

    def test_private_invalid(self):
        report = self.run_with_private({"invalid": "the policy produced a logit or value that is not finite"})
        self.assert_scored_zero(report)

    def test_private_timed_out(self):
        report = self.run_with_private({"timed_out": True})
        self.assert_scored_zero(report)


class GraderFaults(unittest.TestCase):
    def test_fault_hides_detail(self):
        """A crash of the private evaluation leaves no reward.json, and the grader's output, which
        the agent sees when a grade fails, names neither the bank nor the exit status."""
        detail = RuntimeError("the evaluation of private failed (-11): Segmentation fault")
        with tempfile.TemporaryDirectory() as out, mock.patch.object(grade, "grade", side_effect=detail), \
                mock.patch.object(sys, "argv", ["grade.py", "--out", out]):
            with self.assertRaises(SystemExit) as stopped:
                grade.main()
            self.assertNotIn("private", str(stopped.exception.code))
            self.assertNotIn("-11", str(stopped.exception.code))
            self.assertFalse((Path(out) / "reward.json").exists())
            self.assertIn("Segmentation fault", (Path(out) / "report.json").read_text())


class Evaluations(unittest.TestCase):
    def test_limit_kills(self):
        """An evaluation still running at its limit is killed and reported as timed out."""
        with tempfile.TemporaryDirectory() as folder:
            policy = small_policy(Path(folder) / "policy")
            self.assertEqual(grade.play(policy, grade.BANKS["public"], 2.0), {"timed_out": True})
            leftover = subprocess.run(["pgrep", "-f", "evaluate.py"], capture_output=True, text=True)
            self.assertEqual(leftover.stdout.strip(), "")

    def test_same_numbers(self):
        """Two evaluations of one policy, with different numbers of workers, play the same games."""
        sys.path.insert(0, "/tests/evaluator")
        import runtime

        with tempfile.TemporaryDirectory() as folder:
            policy = small_policy(Path(folder) / "policy", seed=1)
            first = runtime.evaluate(policy, grade.BANKS["public"], workers=8, max_steps=256)
            second = runtime.evaluate(policy, grade.BANKS["public"], workers=3, max_steps=256)
        for key in ("score", "strata", "episode_scores", "episode_checksums", "actions_checksum"):
            self.assertEqual(first[key], second[key])

    def test_banks(self):
        """The public bank has 24 worlds and the private bank 48, and no seed is in both."""
        data = (grade.BANKS["public"] / "maps.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<I", data)[0], 24)
        private = (grade.BANKS["private"] / "maps.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<I", private)[0], 48)
        public_seeds = {seed for seed, _ in struct.iter_unpack("<II", data[4:])}
        private_seeds = {seed for seed, _ in struct.iter_unpack("<II", private[4:])}
        self.assertFalse(public_seeds & private_seeds)
        self.assertEqual(len(json.loads((grade.BANKS["private"] / "levels.json").read_text())), 48)


if __name__ == "__main__":
    unittest.main()
