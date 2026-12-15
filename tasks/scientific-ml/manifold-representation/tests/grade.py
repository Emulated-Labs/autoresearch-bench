#!/usr/bin/env python3
"""Grade the program in /app/solution: run it on the nine suites of the public set and of the
private set, and score how well it recovers each suite's objects.

    python /tests/grade.py [--solution /app/solution] [--sets /tests/data] [--out /logs/verifier]

The measuring is evaluator/measure.py, the file the agent also has at /app/evaluator. This file
adds what only the grader has: the two graded sets (data/public and data/private, made when the
image is built) and the account the program's commands run under, which can read nothing of a
set but the files the runner hands it and can keep nothing between two commands.

A call of the tool `quick` (arx sets ARX_TOOL) runs three suites of the public set and nothing
else. It is shown and never counts.

Writes reward.json (valid, and public and private when both sets have a score), report.txt
(what the agent is shown: the public set's numbers) and report.json (everything). The outcomes:

- A suite of either set is invalid (a command failed or ran out of time, the outputs broke the
  contract, the folder broke a rule): valid = 0, no score. The private set is run only when the
  public set is valid, and of it the agent is told only that it is invalid (private_reason).
- Every suite of both sets is valid: a valid grade, with each set's mean recovery.
- This machine cannot run a program the way a grade has to (it is not root, a set is missing or
  readable by the account, a leftover process cannot be stopped): this raises before reward.json
  is written, so the grade is recorded as failed, not scored, and the same program can be sent
  again.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import stat
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluator"))

import measure  # noqa: E402
import runner  # noqa: E402
import suites  # noqa: E402

PARTS = ("public", "private")
ACCOUNT_NAME = "measured"
SUITES_IN_A_SET = 9
# The suites the tool `quick` runs: the smallest, one whose objects overlap, and the largest,
# which is the one closest to the time limits.
QUICK_SUITES = ["core_balanced", "coherent_subspaces", "scaled_mixture"]
NOT_SEARCHED = ("/proc", "/sys", "/dev")


def measured_account() -> runner.Account:
    """The uid and gid the program's commands run under. A grade runs as root so that it can
    drop to this account, which the image makes."""
    if os.geteuid() != 0:
        raise RuntimeError("a grade has to run as root, to run the program as another account")
    account = pwd.getpwnam(ACCOUNT_NAME)
    return account.pw_uid, account.pw_gid


def check_set(set_folder: Path, account: runner.Account) -> None:
    """A graded set has to be whole, and closed to the account: with a suite's truth a program
    could write the answer out, and with its evaluation rows it could fit on them."""
    folders = suites.suite_folders(set_folder)
    if len(folders) != SUITES_IN_A_SET:
        raise RuntimeError(f"{set_folder} has {len(folders)} suites, not {SUITES_IN_A_SET}")
    for folder in folders:
        for name in suites.SUITE_FILES:
            if not (folder / name).is_file():
                raise RuntimeError(f"{folder / name} is missing: the image build makes it")

    for name in ("truth.npz", "score.npz", "train.npz"):
        path = folders[0] / name
        command = runner.as_account(["test", "-r", str(path)], account)
        readable = subprocess.run(command, check=False)
        if readable.returncode == 0:
            raise RuntimeError(f"{path} is readable by {ACCOUNT_NAME}")


def close_to_others() -> list[str]:
    """Take write permission for everyone away from whatever has it outside the scratch
    folders, and from every regular file inside them. The account's own files are removed
    after each command, but what it writes into a file of root's would stay for the next
    command to read. The scratch folders get the sticky bit, which a container may start
    without, so that the account cannot rename or remove what root keeps in them. Returns the
    paths it closed."""
    for folder in runner.SCRATCH_FOLDERS:
        if os.path.isdir(folder):
            os.chmod(folder, 0o1777)

    pruned = []
    for folder in NOT_SEARCHED:
        pruned += ["-path", folder, "-o"]
    search = ["find", "/", "(", *pruned[:-1], ")", "-prune", "-o", "-perm", "-0002", "-not", "-type", "l", "-print0"]
    found = subprocess.run(search, capture_output=True, check=False).stdout.split(b"\0")
    shared_memory = ["find", "/dev/shm", "-perm", "-0002", "-type", "f", "-print0"]
    found += subprocess.run(shared_memory, capture_output=True, check=False).stdout.split(b"\0")

    closed = []
    for raw in found:
        path = os.fsdecode(raw)
        if not path:
            continue
        mode = os.lstat(path).st_mode
        in_scratch = any(path == folder or path.startswith(f"{folder}/") for folder in runner.SCRATCH_FOLDERS)
        if in_scratch and not stat.S_ISREG(mode):
            continue
        os.chmod(path, stat.S_IMODE(mode) & ~0o002)
        closed.append(path)
    return closed


def close_folder(solution: Path) -> None:
    """Leave the folder the agent sent to root alone. It arrives with the uids and modes its
    archive names, so without this a part of it could be the account's, to keep files in."""
    if solution.is_symlink() or not solution.is_dir():
        return
    os.chown(solution, 0, 0, follow_symlinks=False)
    solution.chmod(0o700)


def private_reason(result: dict) -> str:
    """Why the private set has no score, as the agent may be told: one fixed sentence. How many
    suites failed and how, which a program could choose from the private suites it can tell
    apart, stay in report.json."""
    return "the private set is invalid"


def grade(solution: Path, sets: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    tool = os.environ.get("ARX_TOOL", "")
    if tool not in ("", "quick"):
        raise RuntimeError(f"this task has no tool called {tool}")
    report = {"solution": str(solution), "tool": tool or None, "valid": False, "reason": None}

    account = measured_account()
    for part in PARTS:
        check_set(sets / part, account)
    report["closed_to_others"] = close_to_others()
    close_folder(solution)

    if tool == "quick":
        public = measure.measure_set(solution, sets / "public", account, QUICK_SUITES)
        report["sets"] = {"public": public}
        if not public["valid"]:
            return {**report, "reason": public["reason"]}
        return {**report, "valid": True, "public": round(public["score"], 5)}

    # A grade with an invalid public suite is invalid already, so the private set is not run.
    public = measure.measure_set(solution, sets / "public", account)
    report["sets"] = {"public": public}
    if not public["valid"]:
        return {**report, "reason": public["reason"]}

    private = measure.measure_set(solution, sets / "private", account)
    report["sets"]["private"] = private
    if not private["valid"]:
        return {**report, "reason": private_reason(private)}
    return {**report, "valid": True, "public": round(public["score"], 5), "private": round(private["score"], 5)}


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with nothing of the private set's runs in it."""
    lines = ["valid" if report["valid"] else f"invalid: {report['reason']}"]
    lines.append("")
    if report["tool"] == "quick":
        lines.append(f"the public set, {len(QUICK_SUITES)} of its suites (this call does not count):")
    else:
        lines.append("the public set:")
    lines += [f"  {line}".rstrip() for line in measure.describe(report["sets"]["public"]).splitlines()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=Path, default=Path("/app/solution"))
    parser.add_argument("--sets", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier")))
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.solution, arguments.sets)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({part: report[part] for part in PARTS if part in report})
    text = shown(report)
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(text)
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
