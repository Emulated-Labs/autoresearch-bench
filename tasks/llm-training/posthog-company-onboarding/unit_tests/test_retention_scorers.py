"""Unit tests of two boundaries of the retention scorers: a reply that cannot be parsed, and the
account HumanEval's programs run under. No model, no GPU.

    python3 -m unittest discover -s unit_tests

Run it from the task's folder: it imports the measuring code from tests/. The account tests need
root on Linux, which is how a grade runs, and are skipped anywhere else. To run them, run this
folder as root in a container of the grading image (tests/Dockerfile), with unit_tests/ copied in
beside tests/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

# the grader's measuring code, from the task's own tests/ folder (unit_tests/ ships to no image)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from evaluator.scorers import humaneval, ifeval  # noqa: E402

DEEP_NESTING = 200_000
AS_ROOT = os.name == "posix" and sys.platform == "linux" and os.geteuid() == 0
SUM_ITEM = humaneval.Item(
    id="test_sum",
    category="humaneval",
    style="completion",
    entry_point="add",
    prompt="def add(first: int, second: int) -> int:\n",
    answer=humaneval.Answer(test="def check(candidate):\n    assert candidate(2, 3) == 5\n"),
)
SUM_SOLUTION = "def add(first, second):\n    return first + second\n"
# What a stand-in for a model's program tries against the scorer's folders, as the account.
RENAME_ATTEMPT = """
import json, os, sys
done = []
for path in sys.argv[1:]:
    try:
        os.rename(path, path + "-moved")
        done.append("renamed " + path)
    except OSError:
        pass
    try:
        os.listdir(path)
        done.append("listed " + path)
    except OSError:
        pass
    try:
        open(os.path.join(os.path.dirname(path), "planted"), "w").close()
        done.append("wrote beside " + path)
    except OSError:
        pass
print(json.dumps(done))
"""
# A program whose first thread ends while another goes on: the exit call ends one thread only.
FIRST_THREAD_ENDS = """
import ctypes, platform, threading, time
threading.Thread(target=lambda: time.sleep(600)).start()
exit_one_thread = 60 if platform.machine() == "x86_64" else 93
ctypes.CDLL(None).syscall(exit_one_thread, 0)
"""
# A program that leaves a process behind in a session of its own, then answers as asked.
LEAVES_A_PROCESS = (
    "import os, time\nif os.fork() == 0:\n    os.setsid()\n    time.sleep(600)\n    os._exit(0)\n"
) + SUM_SOLUTION
# The signalling child as it is when the account got to it first: it takes the ids and is stopped.
STOPPED_CHILD = """import os
import signal
import sys

os.setgroups([])
os.setgid(int(sys.argv[2]))
os.setuid(int(sys.argv[1]))
os.kill(os.getpid(), signal.SIGSTOP)
"""


def status_of(process_id: int) -> dict[str, str]:
    """The fields of a process's status, empty when it is gone."""
    try:
        lines = Path(f"/proc/{process_id}/status").read_text().splitlines()
    except OSError:
        return {}
    return {name: value.strip() for name, _, value in (line.partition(":") for line in lines)}


class UnparsableReplies(unittest.TestCase):
    """A reply nested too deep to parse is one item wrong, and raises nothing."""

    def test_python_nested_too_deep_does_not_compile(self) -> None:
        for source in (
            "value = " + "-" * DEEP_NESTING + "1\n",
            "value = " + "1+" * DEEP_NESTING + "1\n",
            "value = " + "(" * DEEP_NESTING + ")" * DEEP_NESTING + "\n",
            "value = " + "[" * DEEP_NESTING + "]" * DEEP_NESTING + "\n",
        ):
            self.assertFalse(humaneval._compiles(source))
            self.assertEqual(humaneval._definitions_only(source), source)

    def test_a_solution_nested_too_deep_fails_its_item(self) -> None:
        deep = "def add(first, second):\n    return " + "-" * DEEP_NESTING + "1\n"
        for reply in (deep, f"```python\n{deep}```", "```python\n" + "(" * DEEP_NESTING):
            verdict = humaneval.score(SUM_ITEM, reply)
            self.assertFalse(verdict.ok)
            self.assertIn(verdict.error_type, ("syntax_error", "no_solution", "test_failed"))

    def test_json_nested_too_deep_is_not_json(self) -> None:
        for reply in ("[" * DEEP_NESTING, "[" * DEEP_NESTING + "]" * DEEP_NESTING, "9" * 100_000):
            self.assertFalse(ifeval._json_format(reply, {}))
            self.assertFalse(ifeval._json_format(f"```json\n{reply}\n```", {}))
        self.assertTrue(ifeval._json_format('```json\n{"a": [1, 2]}\n```', {}))


@unittest.skipUnless(AS_ROOT, "the account tests need root on Linux, as a grade has")
class DemotedAccount(unittest.TestCase):
    """What the account a solution runs under can do to the scorer, and what is left of it."""

    def setUp(self) -> None:
        self.user_id, self.group_id = humaneval.execution_identity()
        self.addCleanup(humaneval.end_account, self.user_id, self.group_id)

    def as_account(self, program: str, *arguments: str) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", program, *arguments],
            user=self.user_id,
            group=self.group_id,
            extra_groups=[],
            cwd="/",
            env={},
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.addCleanup(process.stdout.close)
        return process

    def test_the_account_cannot_rename_or_enter_the_scorers_folders(self) -> None:
        worker = humaneval.Worker(SUM_SOLUTION, "add", 30.0)
        self.addCleanup(worker.close)
        parent = humaneval.SANDBOX_PARENT
        self.assertEqual(os.path.dirname(worker.directory), parent)
        self.assertEqual(os.path.dirname(worker.control), parent)
        self.assertTrue(humaneval.root_only(parent))

        paths = (worker.directory, worker.control, parent)
        attempt = self.as_account(RENAME_ATTEMPT, *paths)
        done = json.loads(attempt.communicate(timeout=60)[0])
        self.assertEqual(done, [f"listed {worker.directory}"])
        self.assertTrue(all(os.path.isdir(path) for path in paths))

    def test_a_solution_runs_and_what_it_left_behind_is_gone(self) -> None:
        verdict = humaneval.run_battery(SUM_ITEM, LEAVES_A_PROCESS, 30.0)
        self.assertTrue(verdict.ok, verdict)
        self.assertEqual(humaneval.account_processes(self.user_id), [])

    def test_a_first_thread_that_ended_is_counted_killed_and_gone(self) -> None:
        program = self.as_account(FIRST_THREAD_ENDS)
        deadline = time.monotonic() + 30
        fields: dict[str, str] = {}
        while time.monotonic() < deadline and not fields.get("State", "").startswith("Z"):
            time.sleep(0.05)
            fields = status_of(program.pid)
        self.assertTrue(fields.get("State", "").startswith("Z"), fields.get("State"))
        self.assertGreater(humaneval.thread_count(fields), 1)
        self.assertIn(program.pid, humaneval.account_processes(self.user_id))

        humaneval.end_account(self.user_id, self.group_id)
        self.assertEqual(humaneval.account_processes(self.user_id), [])
        self.assertEqual(program.wait(timeout=30), -signal.SIGKILL)

    def test_a_stopped_signalling_child_does_not_hold_the_caller(self) -> None:
        bystander = self.as_account("import time\ntime.sleep(600)\n")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if bystander.pid in humaneval.account_processes(self.user_id):
                break
            time.sleep(0.05)
        started = time.monotonic()
        sent = humaneval.signal_account(self.user_id, self.group_id, STOPPED_CHILD)
        waited = time.monotonic() - started
        self.assertFalse(sent)
        self.assertLess(waited, humaneval.KILL_WAIT_SECONDS + 2)
        self.assertIn(bystander.pid, humaneval.account_processes(self.user_id))

        started = time.monotonic()
        humaneval.end_account(self.user_id, self.group_id, STOPPED_CHILD)
        self.assertLess(time.monotonic() - started, humaneval.KILL_WAIT_SECONDS + 5)
        self.assertEqual(humaneval.account_processes(self.user_id), [])
        self.assertEqual(bystander.wait(timeout=30), -signal.SIGKILL)

    def test_the_kill_goes_out_when_nothing_is_running(self) -> None:
        self.assertEqual(humaneval.account_processes(self.user_id), [])
        self.assertTrue(humaneval.signal_account(self.user_id, self.group_id))


class OtherAccounts(unittest.TestCase):
    """Without root nothing is demoted, and the scorer works in the default temporary folder."""

    @unittest.skipIf(AS_ROOT, "this is the caller that is not root")
    def test_a_caller_that_is_not_root_has_no_account_to_end(self) -> None:
        self.assertEqual(humaneval.execution_identity(), (-1, -1))
        self.assertIsNone(humaneval.sandbox_parent(-1))
        humaneval.end_account(-1, -1)


if __name__ == "__main__":
    unittest.main()
