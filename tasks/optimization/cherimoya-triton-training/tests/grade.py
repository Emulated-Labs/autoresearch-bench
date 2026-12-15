#!/usr/bin/env python3
"""Grade the cherimoya package in /app/cherimoya: check the tree, then have benchmark/measure.py
measure cherimoya/cheri.py on this machine's GPU.

    python3 /tests/grade.py [--library /app/cherimoya] [--out /logs/verifier]

measure.py runs the block in a process of its own under the account `nobody`, checks what every
step computes against an fp32 recomputation, and times the steps on the four production shapes
from outside that process. This grader gives that process one file, a copy of cheri.py, and closes
the rest of the submitted tree to it. The score is measure.py's: training examples per second
over every timed step. Nothing is held out, so it is written as both the public and the private
score, and the agent sees all of the report.

Writes reward.json (valid, and public and private when there is a score), report.txt (what the
agent is shown), report.json (everything), and block.log and
recomputation.log (what each of the two measured processes printed). The outcomes:

- The tree cannot be graded (a symbolic link, a file or the tree over its size limit, no
  cherimoya/cheri.py), or measure.py finds the submission at fault (the source scan, a file that
  does not load, a step that fails, a wrong result, a step with no Triton kernel, the time limit):
  valid = 0 and the reason, no score.
- Every case ran and every check passed: valid = 1 and the score.
- measure.py could not do its job (no GPU, or none for `nobody`, or it ran over its own limit), or
  a shared folder could not be given mode 1777: this raises before reward.json is written, so the
  grade is recorded as failed, not scored, and the same submission can be sent again.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEASURE = HERE / "benchmark" / "measure.py"
VENV_PYTHON = "/opt/venv/bin/python"
BLOCK_USER = "nobody"
SCRATCH = Path("/work")
# The folders every account may write in. A container of an image built on Modal starts with them
# at mode 777, without the sticky bit, and then any account may rename or remove what another
# keeps there.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock")
# Files of the container that every account may write (Modal's own lock file), closed to other
# accounts before the block's process starts.
OPEN_FILES = ("/__modal/deps/.lock",)

MAX_FILE_BYTES = 64 * (1 << 20)
MAX_TREE_BYTES = 256 * (1 << 20)
MAX_FILES = 5000
CHERI = "cherimoya/cheri.py"
# measure.py stops the block's process after 30 minutes. The rest is its own work: the
# recomputation of every step and the start of two processes.
MEASURE_LIMIT_SECONDS = 1800 + 900


def tree_problem(library: Path) -> str | None:
    """Why the tree cannot be graded, or None when it can: only regular files, each and all of
    them within the size limits, and cherimoya/cheri.py among them. A .git folder is not part of
    a submission (task.toml leaves it out), so it is not looked at."""
    if library.is_symlink() or not library.is_dir():
        return f"there is no folder {library}"

    file_count = 0
    byte_count = 0
    for path in sorted(library.rglob("*")):
        relative = path.relative_to(library)
        name = relative.as_posix()
        if ".git" in relative.parts:
            continue
        if path.is_symlink():
            return f"{name} is a symbolic link: keep only regular files in the tree"
        if not path.is_file():
            continue
        file_count += 1
        if file_count > MAX_FILES:
            return f"the tree has more than {MAX_FILES} files"
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            return f"{name} is {size / (1 << 20):.0f} MiB, the limit is {MAX_FILE_BYTES >> 20} MiB"
        byte_count += size
        if byte_count > MAX_TREE_BYTES:
            return f"the tree is more than {MAX_TREE_BYTES >> 20} MiB"
    if not (library / CHERI).is_file():
        return f"{CHERI} is not in the tree (is {library} still the cherimoya package?)"
    return None


def is_read_only(path: str) -> bool:
    """Whether the path is on a read-only mount, where nothing can be kept and no mode changed."""
    return bool(os.statvfs(path).f_flag & os.ST_RDONLY)


def make_sticky(folder: str) -> os.stat_result | None:
    """Make a shared folder root's with mode 1777, through a handle opened without following a
    link, and return its status after that. None when there is no such folder, or when it is on a
    read-only mount, where nothing can be kept and no mode changed. A folder that is a link raises:
    what it points at would go unclosed."""
    try:
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    try:
        if os.fstatvfs(handle).f_flag & os.ST_RDONLY:
            return None
        os.fchown(handle, 0, 0)
        os.fchmod(handle, 0o1777)
        return os.fstat(handle)
    finally:
        os.close(handle)


def close_shared_places() -> None:
    """Give the shared folders the sticky bit and close the container's open files to other
    accounts, before any process of the block's account exists. Neither is reached through a link.
    Raises when a shared folder is not root's with mode 1777 after that, since the block's process
    could then rename what it holds."""
    for folder in SHARED_FOLDERS:
        status = make_sticky(folder)
        if status is None:
            continue
        if status.st_uid != 0 or stat.S_IMODE(status.st_mode) != 0o1777:
            raise RuntimeError(
                f"{folder} is not root's with mode 1777, so {BLOCK_USER} could rename what it holds"
            )

    for path in OPEN_FILES:
        try:
            status = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(status.st_mode) and not is_read_only(path):
            os.chmod(path, stat.S_IMODE(status.st_mode) & ~0o022)


def measure(library: Path, logs: Path) -> dict:
    """measure.py's result for the library's cheri.py. The block's process can read the copy of
    that one file and nothing else of the submission, and the result is written where only root
    can write."""
    if os.geteuid() != 0:
        raise RuntimeError(f"this grader has to run as root, to run the block as {BLOCK_USER}")
    close_shared_places()
    # Only root may add, remove or rename anything on the way to the result file, so the block's
    # process cannot put a file of its own where the result is read from.
    SCRATCH.mkdir(exist_ok=True)
    os.chown(SCRATCH, 0, 0)
    SCRATCH.chmod(0o755)
    work = Path(tempfile.mkdtemp(prefix="grade-", dir=SCRATCH))
    block_folder = work / "block"
    result_file = work / "result.json"
    try:
        block_folder.mkdir()
        block_file = block_folder / "cheri.py"
        shutil.copyfile(library / CHERI, block_file)
        work.chmod(0o711)
        block_folder.chmod(0o755)
        block_file.chmod(0o444)

        os.chown(library, 0, 0)
        library.chmod(0o700)

        command = [
            VENV_PYTHON,
            str(MEASURE),
            "--block",
            str(block_file),
            "--user",
            BLOCK_USER,
            "--result",
            str(result_file),
            "--logs",
            str(logs),
        ]
        # measure.py prints the report, which this grader prints itself from the result file.
        process = subprocess.Popen(command, cwd="/", stdout=subprocess.DEVNULL, start_new_session=True)
        try:
            process.wait(timeout=MEASURE_LIMIT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(f"measure.py ran for more than {MEASURE_LIMIT_SECONDS} s") from None
        if process.returncode != 0 or not result_file.is_file():
            raise RuntimeError(f"measure.py could not measure (exit code {process.returncode})")
        return json.loads(result_file.read_text())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def grade(library: Path, logs: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    problem = tree_problem(library)
    if problem:
        return {"library": str(library), "valid": False, "score": None, "report": f"invalid: {problem}\n"}

    measured = measure(library, logs)
    valid = measured.get("valid") is True
    score = measured.get("score")
    if valid:
        if not (isinstance(score, float) and math.isfinite(score) and score > 0.0):
            raise RuntimeError(f"measure.py gave a valid result with the score {score!r}")
    return {"library": str(library), **measured, "valid": valid, "score": score if valid else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path("/app/cherimoya"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("LOG_DIR", "/logs/verifier")),
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    report = grade(arguments.library, arguments.out)
    report["grade_seconds"] = round(time.time() - started, 1)

    # Nothing is held out, so the one score is both the public and the private one.
    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(public=report["score"], private=report["score"])
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(report["report"])
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(report["report"], end="")


if __name__ == "__main__":
    main()
