"""The instruction an agent reads in an arx run of an Autoresearch Bench task: instruction.md as written, with the
"You have N hours" sentence set to the run's budget. arx adds nothing else. Run from the repository root
with the public arx importable:

    uv run --project <public arx checkout> python tools/instruction.py tasks/<group>/<task>
"""

from __future__ import annotations

import sys
from pathlib import Path

from arx.runs import instruction_for_run
from arx.task import load_task

ROOT = Path(__file__).resolve().parent.parent


def agent_instruction(task_dir: Path) -> str:
    """As runs.py builds it for a run with the task's own budget."""
    task = load_task(task_dir)
    return instruction_for_run(task.instruction_path.read_text(), task.agent_timeout_sec)


if __name__ == "__main__":
    print(agent_instruction(ROOT / sys.argv[1]))
