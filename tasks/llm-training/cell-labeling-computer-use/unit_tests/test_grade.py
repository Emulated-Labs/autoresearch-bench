"""The grade's time limit, with a stand-in for the evaluation so that no GPU is needed."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Runs tests/grade.py's main with the GPU check, the checkpoint check and the evaluation replaced.
# Its arguments: the tests folder, the output folder, the time limit in seconds, and whether the
# stand-in evaluation returns at once ("fast") or hangs ("slow") after it has scored four images of
# 10 commands each (episodes 000 to 002 are public, 003 private) and recorded 16 commands of a
# fifth (004, private), as the evaluator's loop records them. "slow-print-fails" is "slow" with a
# print that raises, as a closed stdout would.
STAND_IN = """
import json, sys, time
from pathlib import Path

tests, out, limit, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, tests)
import torch, grade

hidden = json.loads((Path(tests) / "hidden_data" / "manifest.json").read_text())["episodes"]
scored = {"steps": 10, "invalid": 0, "done": True, "map": 0.5}
rows = [{"id": episode["id"], "stratum": episode["stratum"], **scored} for episode in hidden]


def evaluate(checkpoint, data, base, output, resume=False):
    Path(output).mkdir(parents=True, exist_ok=True)
    if mode.startswith("slow"):
        partial = {"episodes": rows[:4], "complete": False}
        (Path(output) / "partial_report.json").write_text(json.dumps(partial))
        for index, count in enumerate((10, 10, 10, 10, 16)):
            batch = Path(output) / f"batch_{index:03}"
            batch.mkdir()
            (batch / "resume.json").write_text(json.dumps({"counts": [count]}))
        time.sleep(600)
    return {"episodes": rows, "seconds": 1.5, "gpu": "stand-in"}


torch.cuda.is_available = lambda: True
grade.refused = lambda checkpoint: None
grade.TIME_LIMIT_SECONDS = limit
grade.evaluate = evaluate
if mode == "slow-print-fails":
    def print_that_fails(*arguments, **options):
        raise OSError("stdout is closed")
    grade.print = print_that_fails
sys.argv = ["grade.py", "--checkpoint", out, "--out", out]
grade.main()
"""


def run_grade(limit_seconds: int, mode: str) -> tuple[int, dict, str, dict]:
    """One grade with the stand-in evaluation: its exit code, reward.json, report.txt and
    report.json. The subprocess's own limit fails the test if the grade does not end by itself."""
    with tempfile.TemporaryDirectory() as out:
        arguments = [str(ROOT / "tests"), out, str(limit_seconds), mode]
        command = [sys.executable, "-c", STAND_IN, *arguments]
        done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)

        reward = json.loads((Path(out) / "reward.json").read_text())
        shown = (Path(out) / "report.txt").read_text()
        report = json.loads((Path(out) / "report.json").read_text())
    return done.returncode, reward, shown, report


class TimeLimitTests(unittest.TestCase):
    def test_an_evaluation_at_the_limit_ends_as_an_invalid_grade(self) -> None:
        exit_code, reward, shown, report = run_grade(1, "slow")

        self.assertEqual(exit_code, 0)
        self.assertEqual(reward, {"valid": 0})
        self.assertEqual(
            shown,
            "invalid: the evaluation reached its time limit of 1 s with 3 of the 6 public images "
            "finished and at least 30 commands done on them, and a grade over the limit gets no "
            "score\n",
        )
        stopped = {
            "limit_seconds": 1,
            "public_images_finished": 3,
            "public_commands_done": 30,
            "images_finished": 4,
            "commands_done": 56,
        }
        self.assertEqual(report["time_limit_reached"], stopped)
        self.assertNotIn("private", report)

    def test_a_write_that_raises_at_the_limit_still_ends_the_grade(self) -> None:
        """The files are written before the print that raises, and the process ends all the same:
        the grade does not go on to be scored past the limit."""
        exit_code, reward, shown, report = run_grade(1, "slow-print-fails")

        self.assertEqual(exit_code, 0)
        self.assertEqual(reward, {"valid": 0})
        self.assertTrue(shown.startswith("invalid: the evaluation reached its time limit of 1 s"))
        self.assertEqual(report["time_limit_reached"]["commands_done"], 56)

    def test_an_evaluation_inside_the_limit_is_scored(self) -> None:
        exit_code, reward, shown, report = run_grade(3600, "fast")

        self.assertEqual(exit_code, 0)
        self.assertEqual(reward, {"valid": 1, "public": 0.5, "private": 0.5})
        time_line = "evaluation time: 1.5 s of the 3,600 s limit, for all 12 images, on stand-in"
        self.assertIn(time_line, shown)
        self.assertEqual(report["evaluation_commands"], 120)
        self.assertNotIn("time_limit_reached", report)

    def test_the_verifier_timeout_leaves_room_after_the_limit(self) -> None:
        """arx ends a grade at task.toml's verifier timeout as a failed grade with no report, so
        the evaluation's own limit has to come first, with room for the rest of the grade."""
        contract = json.loads((ROOT / "tests" / "evaluator" / "contract.json").read_text())
        task = tomllib.loads((ROOT / "task.toml").read_text())

        room = task["verifier"]["timeout_sec"] - contract["evaluation_time_limit_seconds"]

        self.assertGreaterEqual(room, 600)


if __name__ == "__main__":
    unittest.main()
