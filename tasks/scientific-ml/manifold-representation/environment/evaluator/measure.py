#!/usr/bin/env python3
"""Run a program on a set of suites and score what it recovers.

    python measure.py [--solution /app/solution] [--set /app/data/dev_1] [--suites a,b] [--json <file>]

This is the file a grade runs, once on each graded set. For every suite of the set it runs the
program's fit on the training rows and its transform on the evaluation rows (runner.py, which
holds the limits and the checks), pairs the learned objects with the true ones on the matching
rows, and scores the scoring rows (metrics.py).

A suite is valid when every command finished inside its time, the outputs kept the contract,
and the two errors below are within their limits. A set has a score when all of its suites are
valid: the mean of their recoveries.

Here the commands run as whoever started this file, and the times are this machine's. Run one
at a time: two runs that share the CPUs are each slower. --suites names the suites to run (all
nine without it), and --json also writes everything measured to a file.

What it prints is what a grade's report shows for the public set: the set's score, and a line
for each suite with

    recovery           the suite's score
    objects            G, the number of objects the program learned
    discovery AP       the mean, over the true objects, of the adjusted average precision of the
                       paired object's presence scores (not scored)
    reconstruction R2  how much of the scoring rows the reconstruction explains (not scored)
    active per row     the mean number of learned objects with a contribution in a row (not scored)
    fit s              the seconds fit took
    transform s        the slowest of the three transform calls that share one limit
    mixed s            the seconds of the transform call on the mixed rows, which has its own limit

An invalid suite has the name of its fault and the reason in place of its numbers. After the
table comes the end of what the commands of the first invalid suite printed (at most 30 lines
and 2,000 characters), so a program can print what its author wants to see. The file --json
writes holds more for each suite: how well a paired object keeps the neighbourhoods of the true
one, how well it follows a change in one object between two paired rows, how often presence is
right at a threshold, how far the presence scores agree with which contributions are active,
the additive and permutation errors, the seconds of every call, and how many files and bytes
the run folder held after fit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metrics  # noqa: E402
import protocol  # noqa: E402
import runner  # noqa: E402
import suites  # noqa: E402

# The most by which the contributions and the bias may miss the reconstruction, relative to the
# size of the data, and the most the outputs may move when the rows are permuted, relative to
# their own size.
ADDITIVE_LIMIT = 1e-3
PERMUTATION_LIMIT = 1e-3
REASON_CHARACTERS = 300
LOG_LINES_SHOWN = 30
LOG_CHARACTERS_SHOWN = 2_000


def printable(reason: str) -> str:
    """A reason on one line that any file can hold. A reason can carry a file name the program
    chose, and a name can hold line breaks and bytes that are no text."""
    one_line = " ".join(reason.split())
    return one_line.encode("utf-8", "backslashreplace").decode("utf-8")[:REASON_CHARACTERS]


def invalid_suite(name: str, reason: str, started: float, log: str) -> dict:
    """A suite that has no score, with the fault's name, the reason and the end of what the
    program's commands printed."""
    return {
        "suite": name,
        "valid": False,
        "fault": runner.classify_fault(reason),
        "reason": printable(reason),
        "seconds": round(time.monotonic() - started, 1),
        "log": log,
    }


def measure_suite(
    prepared: runner.PreparedSubmission,
    suite: suites.Suite,
    account: runner.Account | None = None,
) -> dict:
    """One suite: run the program on it, check what it wrote, and score it."""
    started = time.monotonic()
    try:
        run = runner.run_suite(prepared, suite, account)
    except runner.SubmissionError as problem:
        return invalid_suite(suite.name, str(problem), started, problem.log)

    additive_error = protocol.additive_error(run.score, suite.score.x)
    permutation_error = protocol.permutation_error(run.score, run.permuted, run.permutation_inverse)
    if additive_error > ADDITIVE_LIMIT:
        reason = f"additive error {additive_error:.3e} is above {ADDITIVE_LIMIT:.0e}"
        return invalid_suite(suite.name, reason, started, run.log)
    if permutation_error > PERMUTATION_LIMIT:
        reason = f"permutation error {permutation_error:.3e} is above {PERMUTATION_LIMIT:.0e}"
        return invalid_suite(suite.name, reason, started, run.log)

    pairing = metrics.match_factors(suite.match, run.match)
    measured = metrics.score_prediction(suite.score, run.score, pairing)
    return {
        "suite": suite.name,
        "valid": True,
        "fault": None,
        "reason": None,
        "recovery": measured.recovery,
        "objects": run.score.n_features,
        "metrics": asdict(measured),
        "additive_error": additive_error,
        "permutation_error": permutation_error,
        "presence_agreement": protocol.presence_contribution_agreement(run.score),
        "fit_seconds": round(run.fit_seconds, 2),
        "transform_seconds": [round(seconds, 2) for seconds in run.transform_seconds],
        "fit_left": {"files": run.fit_left[0], "bytes": run.fit_left[1]},
        "seconds": round(time.monotonic() - started, 1),
        "log": run.log,
    }


def measure_set(
    solution: Path,
    set_folder: Path,
    account: runner.Account | None = None,
    suite_names: list[str] | None = None,
) -> dict:
    """A program on every suite of a set (or on the named ones), and the set's score."""
    result = {"set": set_folder.name, "valid": False, "reason": None, "score": None, "suites": []}
    folders = suites.suite_folders(set_folder)
    if suite_names:
        known = {folder.name: folder for folder in folders}
        missing = [name for name in suite_names if name not in known]
        if missing:
            raise FileNotFoundError(f"{set_folder} has no suite {', '.join(missing)}")
        folders = [known[name] for name in suite_names]

    try:
        prepared = runner.prepare_submission(solution, account)
    except runner.SubmissionError as problem:
        reason = printable(str(problem))
        return {**result, "fault": runner.classify_fault(reason), "reason": reason, "log": problem.log}
    try:
        for folder in folders:
            suite = suites.load_suite(folder)
            measured = measure_suite(prepared, suite, account)
            result["suites"].append(measured)
    finally:
        prepared.close()

    result["build_seconds"] = round(prepared.build_seconds, 1)
    invalid = [measured["suite"] for measured in result["suites"] if not measured["valid"]]
    if invalid:
        return {**result, "reason": f"{len(invalid)} of {len(folders)} suites are invalid: {', '.join(invalid)}"}
    recoveries = [measured["recovery"] for measured in result["suites"]]
    return {**result, "valid": True, "score": sum(recoveries) / len(recoveries)}


def shown_log(log: str, where: str) -> list[str]:
    """The end of what a program's commands printed, as lines of a report."""
    if not log.strip():
        return []
    kept = log[-LOG_CHARACTERS_SHOWN:].splitlines()[-LOG_LINES_SHOWN:]
    return ["", f"the end of what the commands printed {where}:", *(f"  {line}".rstrip() for line in kept)]


def describe(result: dict) -> str:
    """A set's result as text: its score, or why it has none, and a line for each suite."""
    count = len(result["suites"])
    if result["valid"]:
        lines = [f"score: {result['score']:.5f} (the mean recovery of {count} suites)"]
    else:
        lines = [f"no score: {result['reason']}"]
    if not result["suites"]:
        return "\n".join([*lines, *shown_log(result.get("log", ""), "before the first suite")])

    lines.append("")
    lines.append(
        f"  {'suite':<22}{'recovery':>9}{'objects':>9}{'discovery AP':>14}{'reconstruction R2':>19}"
        f"{'active per row':>16}{'fit s':>8}{'transform s':>13}{'mixed s':>9}"
    )
    for measured in result["suites"]:
        if not measured["valid"]:
            lines.append(f"  {measured['suite']:<22}invalid ({measured['fault']}): {measured['reason']}")
            continue
        values = measured["metrics"]
        # The first three transforms share one limit, and the one on the mixed rows has its own.
        slowest_transform = max(measured["transform_seconds"][:3])
        mixed_transform = measured["transform_seconds"][3]
        lines.append(
            f"  {measured['suite']:<22}{measured['recovery']:>9.4f}{measured['objects']:>9d}"
            f"{values['adjusted_average_precision']:>14.4f}{values['reconstruction_r2']:>19.4f}"
            f"{values['active_features']:>16.2f}{measured['fit_seconds']:>8.1f}{slowest_transform:>13.1f}"
            f"{mixed_transform:>9.1f}"
        )

    # One invalid suite's output is enough to find a fault by, and keeps a report short.
    first_invalid = next((measured for measured in result["suites"] if not measured["valid"]), None)
    if first_invalid:
        lines += shown_log(first_invalid["log"], f"on {first_invalid['suite']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", type=Path, default=Path("/app/solution"), help="the program's folder")
    parser.add_argument("--set", type=Path, default=Path("/app/data/dev_1"), dest="set_folder", help="the set's folder")
    parser.add_argument("--suites", default="", help="only these suites of the set, separated by commas")
    parser.add_argument("--json", type=Path, default=None, help="also write the result to this file")
    arguments = parser.parse_args()

    suite_names = [name for name in arguments.suites.split(",") if name]
    result = measure_set(arguments.solution, arguments.set_folder, suite_names=suite_names)
    print(f"set {result['set']}")
    print(describe(result))
    if arguments.json:
        arguments.json.write_text(json.dumps(result, indent=2) + "\n")
    sys.exit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
