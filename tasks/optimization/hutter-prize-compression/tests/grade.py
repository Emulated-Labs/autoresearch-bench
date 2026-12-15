#!/usr/bin/env python3
"""Grade the codec in /app/solution: check the folder, measure the codec with measure.sh, and add
up its sizes with score.py.

    python3 /tests/grade.py [--solution /app/solution] [--corpus /app/enwik8-25mb] [--out /logs/verifier]

The score is the size of the archive plus the size of the decompressor, in bytes, and lower is
better. A submission is measured on the whole corpus, and its public and private scores are the
same number, since nothing is held out. A call of the `quick` tool (arx sets ARX_TOOL and
ARX_TOOL_PARAMS) is measured on the first `bytes` of the corpus, which gives an estimate. It is
shown and never counts, whatever `bytes` is, so its reward has no private score.

Writes reward.json (valid, and public and private when there is a score), report.txt (what the
agent is shown) and report.json (everything). measure.sh leaves measure.log (what it printed,
and the end of what each of the codec's steps printed), self-check.txt (each assertion of the
check of its own set-up) and measurements.json beside them. The log is root's alone, and no
program of the codec's is started holding it. The outcomes:

- The folder cannot be graded (no build.sh, too many files and folders, too large): valid = 0,
  no score.
- The codec fails (a scan finds something, the build fails, a limit is passed, the round trip is
  not exact): valid = 0, no score, with the reason and the end of the log.
- The codec works: a valid grade, with its size in bytes.
- measure.sh could not do its job (not root, or its self-check found that a codec's account can
  read or write what it must not): this raises before reward.json is written, so the grade is
  recorded as failed, not scored, and the same solution can be sent again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score as scoring  # noqa: E402

MAX_ENTRIES = 20_000  # files, folders and links
MAX_BYTES = 2 * 1024**3
QUICK_DEFAULT_BYTES = 5_000_000
LOG_TAIL_LINES = 30

Report = dict[str, Any]


def unusable(solution: Path) -> str | None:
    """Why the folder cannot be graded, or None when it can. Every entry counts against the limit
    on entries, a folder and a symbolic link as much as a file, since the grader walks all of
    them several times. The bytes are those of the regular files."""
    if solution.is_symlink() or not solution.is_dir():
        return f"there is no folder {solution}"
    build_script = solution / "build.sh"
    if build_script.is_symlink() or not build_script.is_file():
        return f"there is no {build_script} (it has to be a regular file)"

    entry_count = 0
    byte_count = 0
    for folder, folder_names, file_names in os.walk(solution):
        entry_count += len(folder_names) + len(file_names)
        if entry_count > MAX_ENTRIES:
            return f"{solution} has more than {MAX_ENTRIES:,} files and folders"
        for name in file_names:
            path = Path(folder) / name
            if path.is_symlink() or not path.is_file():
                continue
            byte_count += path.stat().st_size
    if byte_count > MAX_BYTES:
        return f"{solution} has {byte_count:,} bytes of files, more than {MAX_BYTES:,}"
    return None


def what_to_measure() -> tuple[int, bool]:
    """How many leading bytes of the corpus to measure, and whether the grade counts: all of the
    corpus and yes for a submission, the first `bytes` of it and no for a call of `quick`."""
    tool = os.environ.get("ARX_TOOL", "")
    if not tool:
        return scoring.CORPUS_BYTES, True
    if tool != "quick":
        raise RuntimeError(f"this task has no tool called {tool}")
    options = json.loads(os.environ.get("ARX_TOOL_PARAMS", "{}"))
    wanted = int(options.get("bytes") or QUICK_DEFAULT_BYTES)
    return max(1, min(scoring.CORPUS_BYTES, wanted)), False


def host_cpu() -> str:
    """The grading host's CPU as /proc/cpuinfo names it. The time limits are judged on it, so a
    report says which kind of host its grade ran on."""
    wanted = ("vendor_id", "cpu family", "model")
    found: dict[str, str] = {}
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return "unknown"
    for line in lines:
        name, _, value = line.partition(":")
        found.setdefault(name.strip(), value.strip())
    return ", ".join(f"{name} {found.get(name, 'unknown')}" for name in wanted)


def new_log(log: Path) -> int:
    """The log, new and empty, open for writing, and root's alone from the moment it exists: it
    will hold what every step of the codec printed."""
    log.unlink(missing_ok=True)
    return os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)


def measure(solution: Path, corpus: Path, corpus_bytes: int, out: Path) -> tuple[Report, dict[str, int]]:
    """What measure.sh measured on the first corpus_bytes of the corpus (its measurements.json),
    and how many assertions its self-check made and how many of them failed. A measurement that
    could not be made is the grader's fault and raises, so no reward is written for it. The
    assertions that failed are in the error, since that is all of a failed grade that is kept."""
    log = out / "measure.log"
    measurements_file = out / "measurements.json"
    self_check_file = out / "self-check.txt"
    measurements_file.unlink(missing_ok=True)
    self_check_file.unlink(missing_ok=True)

    command = ["bash", str(HERE / "measure.sh"), str(solution), str(corpus), str(out)]
    if corpus_bytes != scoring.CORPUS_BYTES:
        command.append(str(corpus_bytes))
    with open(new_log(log), "wb") as handle:
        finished = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )

    lines = self_check_file.read_text().splitlines() if self_check_file.is_file() else []
    faults = [line.strip() for line in lines if line.startswith("  FAULT  ")]
    held = [line for line in lines if line.startswith("  ok     ")]
    if not measurements_file.is_file():
        raise RuntimeError(f"measure.sh left no measurements (exit {finished.returncode}); see {log}")
    measurements = json.loads(measurements_file.read_text())
    if measurements["status"] == "error":
        found = "\n".join(faults)
        raise RuntimeError(f"measure.sh could not measure the codec: {measurements['reason']}\n{found}")
    return measurements, {"assertions": len(held) + len(faults), "faults": len(faults)}


def grade(solution: Path, corpus: Path, out: Path) -> Report:
    """The whole grade, as report.json keeps it."""
    corpus_bytes, counts = what_to_measure()
    report = {
        "solution": str(solution),
        "corpus_bytes": corpus_bytes,
        "estimate": corpus_bytes != scoring.CORPUS_BYTES,
        "counts": counts,
        "host_cpu": host_cpu(),
        "valid": False,
        "reason": None,
    }

    reason = unusable(solution)
    if reason:
        return {**report, "reason": reason}

    measurements, self_check = measure(solution, corpus, corpus_bytes, out)
    report = {**report, "self_check": self_check, "measurements": measurements}
    if measurements["status"] == "fail":
        return {**report, "reason": measurements["reason"]}

    total = scoring.total_bytes(
        measurements["archive_bytes"],
        measurements["decompressor_bytes"],
        measurements["corpus_bytes"],
    )
    return {**report, "valid": True, "total_bytes": total}


def program_line(measurements: Report, name: str) -> str:
    """One program's line of the report: its time, its peak memory, and how often the grader read
    its memory and how far apart at most, which is what a program with many threads can stretch
    toward the limit on it."""
    return (
        f"{name}: {measurements[f'{name}_seconds']:.1f} s, "
        f"peak memory {measurements[f'{name}_peak_memory_kb']:,} KB, "
        f"memory read {measurements[f'{name}_memory_readings']:,} times, "
        f"at most {measurements[f'{name}_memory_longest_gap_seconds']:.1f} s apart"
    )


def shown(report: Report, log: Path) -> str:
    """report.txt: what the agent sees."""
    if not report["valid"]:
        lines = [f"invalid: {report['reason']}"]
        if "measurements" in report:
            tail = log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]
            lines += ["", "the end of the grader's log:", *(f"  {line}" for line in tail)]
        return "\n".join(lines) + "\n"

    name = "estimated total" if report["estimate"] else "total"
    lines = ["valid"]
    if report["estimate"]:
        lines.append(
            f"measured on the first {report['corpus_bytes']:,} bytes of the corpus: an estimate, "
            "which does not count"
        )
    elif not report["counts"]:
        lines.append("measured on the whole corpus by `quick`, which does not count")

    measurements = report["measurements"]
    archive = f"archive {measurements['archive_bytes']:,}"
    if report["estimate"]:
        archive += f", scaled up to {scoring.CORPUS_BYTES:,} bytes of corpus"
    lines += [
        f"{name}: {report['total_bytes']:,} bytes ({archive}, decompressor "
        f"{measurements['decompressor_bytes']:,})",
        program_line(measurements, "compress"),
        program_line(measurements, "decompress"),
        f"disk used: {measurements['disk_used_kb']:,} KB (for each program, the larger of the "
        "largest drop in free space the monitor saw and the drop when it had ended)",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=Path, default=Path("/app/solution"))
    parser.add_argument("--corpus", type=Path, default=Path("/app/enwik8-25mb"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    report = grade(arguments.solution, arguments.corpus, arguments.out)
    report["grade_seconds"] = round(time.time() - started, 1)

    # A call of `quick` has no private score: it is shown and never decides anything.
    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward["public"] = report["total_bytes"]
        if report["counts"]:
            reward["private"] = report["total_bytes"]
    text = shown(report, arguments.out / "measure.log")
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (arguments.out / "report.txt").write_text(text)
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
