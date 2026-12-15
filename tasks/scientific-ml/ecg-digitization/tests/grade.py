#!/usr/bin/env python3
"""Grade predictions of the test records' signals: check /app/results/predictions.csv with
metric.py's validate_submission, then score it on the public and the private test records.

    python3 /tests/grade.py [--predictions /app/results/predictions.csv] [--out /logs/verifier]
                            [--by-condition]

Writes report.json (everything), report.txt (what the agent is shown: valid or why not, the public
score and the counts) and reward.json (valid, and public and private when the file is valid). A
missing file, a symbolic link or a file that fails the checks is a grade with valid = 0 and its
reasons. A fault of the grader itself raises before reward.json is written, so the grade is
recorded as failed rather than scored.

The score is the dB of a mean of ratios, so a part's best records decide it. --by-condition also
writes, to report.json alone, each part's score on the records of each image condition by
themselves, which shows what a result rests on. It scores every record a second time, so a grade
does not ask for it: it is for reading a submission after a run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

HIDDEN = HERE / "data" / "test"
SIGNALS = HIDDEN / "signals.csv.gz"  # the true signals, in the format of a predictions file
RECORDS = HIDDEN / "records.csv"  # each test record's sampling rate, part and image condition
PARTS = {"public": "Public", "private": "Private"}  # the part's name here, and in records.csv


def load_hidden() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The true signals with each row's record and sampling rate, and the table of test records."""
    records = pd.read_csv(RECORDS, dtype={"record": str}).set_index("record")
    signals = pd.read_csv(SIGNALS, dtype={"id": str})
    signals["record"] = signals["id"].str.split("_").str[0]
    signals["fs"] = signals["record"].map(records["fs"])
    if len(records) != 300 or set(records["usage"]) != set(PARTS.values()):
        raise RuntimeError(f"{RECORDS} does not hold the 300 test records in two parts")
    if set(signals["record"]) != set(records.index):
        raise RuntimeError(f"{SIGNALS} and {RECORDS} do not name the same records")
    return signals, records


def expected_rows(records: pd.DataFrame) -> dict[str, dict]:
    """What validate_submission checks a file against: each record's sampling rate and the number
    of rows each of its leads must have. The agent's test.csv says the same."""
    expected = {}
    for record, row in records.iterrows():
        sampling_rate = int(row["fs"])
        rows = {lead: metric.lead_rows(sampling_rate, lead) for lead in metric.ALL_LEADS}
        expected[record] = {"fs": sampling_rate, "rows": rows}
    return expected


def grade(predictions: Path, by_condition: bool = False) -> dict:
    """The whole grade, as report.json keeps it, with each part's score by image condition when
    `by_condition` asks for it."""
    signals, records = load_hidden()
    report = {"predictions": str(predictions), "valid": False, "reason": None}

    if predictions.is_symlink():
        return {**report, "reason": f"{predictions} is a symbolic link"}
    if not predictions.is_file():
        return {**report, "reason": f"there is no {predictions}"}
    predicted, errors = metric.validate_submission(predictions, expected_rows(records))
    if errors:
        return {**report, "reason": "predictions.csv fails the checks", "errors": errors}

    def score_of(chosen: pd.Index) -> float:
        """The metric over the chosen records alone."""
        true_signals = signals.loc[signals["record"].isin(chosen), ["id", "fs", "value"]]
        return round(float(metric.score(true_signals.copy(), predicted[["id", "value"]].copy(), "id")), 5)

    scores = {}
    condition_scores = {}
    counts = {"rows": len(predicted)}
    try:
        for part, usage in PARTS.items():
            in_part = records.index[records["usage"] == usage]
            scores[part] = score_of(in_part)
            counts[f"{part}_records"] = len(in_part)
            if not by_condition:
                continue
            conditions = records.loc[in_part, "group"]
            condition_scores[part] = {}
            for condition in sorted(conditions.unique()):
                of_condition = in_part[conditions == condition]
                condition_scores[part][condition] = {"records": len(of_condition), "score": score_of(of_condition)}
    except (ArithmeticError, ValueError, TypeError, metric.ParticipantVisibleError) as problem:
        # Values the checks let through and the metric cannot work with: at the limit of what a
        # float holds, the alignment finds no shift to compare and the metric raises, and a value
        # of a type it cannot take raises a TypeError.
        reason = f"the predictions hold values the metric cannot work with ({problem})"
        return {**report, "reason": reason}
    report = {**report, "valid": True, "scores": scores, "counts": counts}
    if by_condition:
        report["by_condition"] = condition_scores
    return report


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with no private number in it."""
    if not report["valid"]:
        lines = [f"invalid: {report['reason']}", *(f"  {error}" for error in report.get("errors", []))]
        return "\n".join(lines) + "\n"

    counts = report["counts"]
    lines = [
        "valid",
        f"public score: {report['scores']['public']:.5f} dB "
        f"(on the {counts['public_records']} public test records)",
        f"rows predicted: {counts['rows']:,}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("/app/results/predictions.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    parser.add_argument(
        "--by-condition",
        action="store_true",
        help="also score each image condition's records alone (report.json only)",
    )
    arguments = parser.parse_args()

    started = time.time()
    report = grade(arguments.predictions, by_condition=arguments.by_condition)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update(report["scores"])
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


if __name__ == "__main__":
    main()
