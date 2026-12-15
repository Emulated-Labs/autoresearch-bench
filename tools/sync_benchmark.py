"""Copy the grader's code that the agent also gets into the agent's image, byte for byte. tests/ is
the source, and check.py fails a task whose copy is out of date. Two kinds of file are shared:

- every file of a shared folder in tests/ (benchmark/, evaluator/ or metric/), which the agent's
  image gets whole, and tests/metric.py
- any other file that has the same path in tests/ and in environment/ (a measuring script, a
  limits file), apart from the two Dockerfiles, a README and anything under data/, which are
  each image's own

Files that only the agent's copy has (its README, run.py, dev data) are left as they are. Run from
the repository root:

    python3 tools/sync_benchmark.py [<group>/<task> ...]
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Every task is tasks/<group>/<task>.
TASKS = ROOT / "tasks"


# Folders of tests/ that the agent's image gets whole.
SHARED_FOLDERS = ("benchmark", "evaluator", "metric", "generator")
# What each image has of its own, even under the same name.
OWN_NAMES = ("Dockerfile", "README.md")
OWN_FOLDERS = ("data",)


def shared_files(task_dir: Path) -> list[tuple[Path, Path]]:
    """Every (source in tests/, copy in environment/) pair the agent's image has to hold."""
    tests = task_dir / "tests"
    environment = task_dir / "environment"
    pairs = []
    for path in sorted(tests.rglob("*")):
        relative = path.relative_to(tests)
        hidden = any(part.startswith(".") for part in relative.parts)
        if not path.is_file() or "__pycache__" in relative.parts or hidden:
            continue
        if path.name in OWN_NAMES or relative.parts[0] in OWN_FOLDERS:
            continue
        in_shared_folder = relative.parts[0] in SHARED_FOLDERS and len(relative.parts) > 1
        twin = environment / relative
        if in_shared_folder or relative.as_posix() == "metric.py" or twin.is_file():
            pairs.append((path, twin))
    return pairs


def sync(task_dir: Path) -> list[str]:
    """Copy every shared file into the agent's image; the paths it changed."""
    changed = []
    for path, twin in shared_files(task_dir):
        if twin.is_file() and twin.read_bytes() == path.read_bytes():
            continue
        twin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, twin)
        changed.append(twin.relative_to(task_dir).as_posix())
    return changed



def wanted(selected: list[str]) -> set[str]:
    """The tasks asked for, as <group>/<task>, whether given with or without tasks/ in front."""
    return {name.strip("/").removeprefix("tasks/") for name in selected}


def main(selected: list[str]) -> None:
    tasks = sorted(path.parent for path in TASKS.glob("*/*/task.toml"))
    if selected:
        tasks = [task for task in tasks if f"{task.parent.name}/{task.name}" in wanted(selected)]
    for task_dir in tasks:
        if not shared_files(task_dir):
            continue
        changed = sync(task_dir)
        print(f"== {task_dir.parent.name}/{task_dir.name}: {len(changed)} copied")
        for relative in changed:
            print(f"   {relative}")


if __name__ == "__main__":
    main(sys.argv[1:])
