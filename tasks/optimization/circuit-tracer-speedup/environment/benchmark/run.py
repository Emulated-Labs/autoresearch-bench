#!/usr/bin/env python3
"""Measure a library on the dev prompts, the way a grade measures it, and print the report a grade
shows.

    python3 /app/benchmark/run.py                       # /app/lat on both devices, as graded
    python3 /app/benchmark/run.py --grid curve          # every length of the grid
    python3 /app/benchmark/run.py --device gpu          # one device
    python3 /app/benchmark/run.py --baseline            # circuit-tracer itself (baseline.py)
    python3 /app/benchmark/run.py --library <folder>    # another copy of a library
    python3 /app/benchmark/run.py --no-limits           # with every time limit lifted
    python3 /app/benchmark/run.py --json result.json    # also keep everything that was measured

The measuring is the grader's own (measure.py): each device in a process of its own, the model
loaded (not timed), the library imported, prepare timed, then at each length of the grid one
warm-up call on the length's dev warm-up prompt and five timed calls, one on each of its five dev
prompts, which the process has seen nothing of until that call, each clocked until its graph has
been read and compared with circuit-tracer's. A length's time and peak memory are the medians of
its five calls. The in-run grid (the default) is the one length each device is graded at, and
the curve grid is every length. The circuit-tracer columns of the report are circuit-tracer's
numbers on the dev prompts as measured on the grading machine, where they have been measured. This
machine is not the grading machine, so run --baseline here to compare with circuit-tracer on this
machine.

--no-limits lifts the time limits (the import, prepare, each call, and the points of a device),
and nothing else: the memory caps and every other rule stay. This machine's CPUs are much slower
at bf16 arithmetic than the grading machine's, so a call on the CPU that a grade would pass can
run past its limit here, and with this option it runs to its end and is compared. A grade never
lifts a limit, and the report says when one was lifted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from measure import (
    ImportFailure,
    library_problem,
    measure_device,
    missing_inputs,
    opener_problems,
    readable_copy,
    warm_page_cache,
)
from report import GATES, record_failures, render

HERE = Path(__file__).resolve().parent
DEVICES = ("gpu", "cpu")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=["in-run", "curve"], default="in-run")
    parser.add_argument("--library", type=Path, default=Path("/app/lat"))
    parser.add_argument("--baseline", action="store_true", help="measure circuit-tracer itself")
    parser.add_argument("--device", choices=[*DEVICES, "both"], default="both")
    parser.add_argument("--no-warm", action="store_true", help="skip reading the model files first")
    parser.add_argument("--no-limits", action="store_true", help="lift every time limit")
    parser.add_argument("--json", type=Path, default=None, help="write everything measured here")
    args = parser.parse_args()
    devices = DEVICES if args.device == "both" else (args.device,)
    cache = Path(os.environ.get("HF_HUB_CACHE", "/arx/models/hf/hub"))

    grid = json.loads((HERE / "grid.json").read_text())
    prompts = {item["id"]: item for item in json.loads((HERE / "dev" / "prompts.json").read_text())}
    baseline = json.loads((HERE / "dev" / "baseline.json").read_text())
    references = HERE / "dev" / "references"
    missing = missing_inputs(grid, args.grid, "dev", list(devices), prompts, references)
    if missing:
        print(f"the benchmark lacks {len(missing)} files it needs: {', '.join(missing)}")
        return 2
    alike = opener_problems(prompts, int(grid["first_token_floor"]))
    if alike:
        print(f"the dev prompts do not start apart: {'; '.join(alike)}")
        return 2
    source, package = (HERE, "baseline") if args.baseline else (args.library, "lat")
    verdict: dict = {
        "split": "dev",
        "grid": args.grid,
        "library": "circuit-tracer" if args.baseline else str(args.library),
        "gates": {gate: {"ok": True, "message": ""} for gate in GATES},
        "devices": {},
        "time_limits": not args.no_limits,
    }

    problem = library_problem(source, package)
    if problem:
        verdict["gates"]["build"] = {"ok": False, "message": problem}
    else:
        if not args.no_warm:
            warmed_bytes, warm_seconds = warm_page_cache(cache)
            print(
                f"read {warmed_bytes / 1e9:.1f} GB of model files in {warm_seconds:.0f} s",
                flush=True,
            )
        scratch = Path(tempfile.mkdtemp(prefix="benchmark-"))
        try:
            tree = readable_copy(source, scratch)
            for device in devices:
                print(f"measuring on the {device}", flush=True)
                work = scratch / f"runner-{device}"
                work.mkdir()
                record: dict = {}
                verdict["devices"][device] = record
                started = time.monotonic()
                try:
                    measure_device(
                        device,
                        tree,
                        package,
                        work,
                        grid,
                        args.grid,
                        "dev",
                        prompts,
                        references,
                        record,
                        cache,
                        time_limits=not args.no_limits,
                    )
                finally:
                    record["session_seconds"] = round(time.monotonic() - started, 1)
        except ImportFailure as failure:
            verdict["gates"][failure.gate] = {"ok": False, "message": str(failure)}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    record_failures(verdict)
    verdict["valid"] = all(gate["ok"] for gate in verdict["gates"].values())
    if args.json:
        args.json.write_text(json.dumps(verdict, indent=1) + "\n")
    print(render(verdict, baseline), end="")
    return 0 if verdict["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
