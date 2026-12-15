"""Unit tests of the start of the server in a measurement: a start that fails, or that has not
come up within the time limit, is ModelNotServed. No model, no GPU: a stand-in takes the
server's place.

    python3 -m unittest discover -s unit_tests

Run it from the task's folder: it imports the measuring code from tests/.
"""

from __future__ import annotations

import signal
import sys
import time
import unittest
from pathlib import Path

# the grader's measuring code, from the task's own tests/ folder (unit_tests/ ships to no image)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from evaluator import measure  # noqa: E402

SHORT_LIMIT = 1  # seconds


class HangingServer:
    """A server whose start never ends."""

    def __init__(self, *arguments: object, **keywords: object) -> None:
        time.sleep(3600)


class FailingServer:
    """A server whose start fails at once, as vLLM does on a checkpoint it cannot load."""

    def __init__(self, *arguments: object, **keywords: object) -> None:
        raise ValueError("the checkpoint's config holds no model")


class StartingServer:
    """A server that comes up."""

    def __init__(self, *arguments: object, **keywords: object) -> None:
        self.arguments = arguments


class ServerStart(unittest.TestCase):
    def setUp(self) -> None:
        self.real_server = measure.Model
        self.real_limit = measure.SERVER_START_SECONDS
        measure.SERVER_START_SECONDS = SHORT_LIMIT

    def tearDown(self) -> None:
        measure.Model = self.real_server
        measure.SERVER_START_SECONDS = self.real_limit

    def test_a_start_that_does_not_come_up_in_time_is_not_served(self) -> None:
        measure.Model = HangingServer
        started = time.monotonic()
        with self.assertRaises(measure.ModelNotServed) as raised:
            measure.serve("/nowhere")
        self.assertLess(time.monotonic() - started, SHORT_LIMIT + 5)
        self.assertIn("did not come up in 1 seconds", str(raised.exception))
        self.assertEqual(signal.alarm(0), 0)

    def test_a_start_that_fails_is_not_served(self) -> None:
        measure.Model = FailingServer
        with self.assertRaises(measure.ModelNotServed) as raised:
            measure.serve("/nowhere")
        self.assertIn("ValueError: the checkpoint's config holds no model", str(raised.exception))
        self.assertEqual(signal.alarm(0), 0)

    def test_a_start_that_comes_up_leaves_no_alarm(self) -> None:
        measure.Model = StartingServer
        handler = signal.getsignal(signal.SIGALRM)
        served = measure.serve("/somewhere")
        self.assertIsInstance(served, StartingServer)
        self.assertEqual(signal.alarm(0), 0)
        self.assertIs(signal.getsignal(signal.SIGALRM), handler)


if __name__ == "__main__":
    unittest.main()
