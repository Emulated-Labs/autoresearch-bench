#!/usr/bin/env python3
"""Grade a library on the GPU and the CPU, and write what arx reads.

    python3 /tests/grade.py [--grid in-run|curve] [--src /app/lat] [--split public|private|dev]
        [--out-dir DIR] [--devices gpu,cpu] [--baseline] [--no-warm]

During a run, arx unpacks a submission at /app/lat and runs test.sh, which runs this on the in-run
grid (one length per device: 48 tokens on the GPU, 8 on the CPU) and the public prompts. After a
run, the same grader, started the same way by arx's own grade script, grades a pulled library or
any stored submission on the curve grid (every length) and the private prompts, and circuit-tracer
itself (benchmark/baseline.py in place of a library). arx passes test.sh no arguments, so the grid,
the split and the baseline switch are also read from the environment (LAT_GRID, LAT_SPLIT and
LAT_BASELINE=1), which a task.toml sets under [verifier.env] (build/grade.py does).

The measuring is benchmark/measure.py, the code a library's author also has at /app/benchmark: at
each length one warm-up call and then five timed calls, each on a prompt of its own, each timed
one clocked until its graph has been read and compared with circuit-tracer's, and the length's
time and peak memory the medians of the five. This file adds what only
the grader has, the held-out prompts, circuit-tracer's graphs of them and its numbers on them
(held_out/), and writes to the output folder ($LOG_DIR, else /logs/verifier):

    reward.json   numbers only, which arx keeps with every grade: valid (1 or 0), each gate as 1 or
                  0, and per device and point the library's and circuit-tracer's numbers
                  (benchmark/report.py)
    report.txt    what the library's author is shown after each grade
    report.json   everything that was measured

A failure does not stop the grade: every length of every device is still measured (see
benchmark/measure.py), and the grade has valid 0 with every failure in report.txt. Only a library
that cannot be imported ends it early. A failure of the grader itself raises after writing
report.json and leaves no reward.json, so arx records the grade as failed. Five things are checked
before anything is measured, and each is such a failure (`grader_problem`): a grid prompt with no
prompt or no circuit-tracer graph in the image (the build makes them, see build/README.md), prompts
that start alike or with a common token, a root grader that cannot drop the library to an account
of its own, a shared folder (/tmp, /var/tmp, /run/lock, /work) that cannot be made root's with mode
1777, and held-out files that account can read.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "benchmark"
HELD_OUT = HERE / "held_out"
sys.path.insert(0, str(BENCHMARK))

from account import Account, as_account, measured_account  # noqa: E402
from measure import (  # noqa: E402
    ImportFailure,
    library_problem,
    measure_device,
    missing_inputs,
    opener_problems,
    readable_copy,
    warm_page_cache,
)
from report import GATES, record_failures, render, reward  # noqa: E402
from session import SessionError  # noqa: E402

DEVICES = ("gpu", "cpu")
SPLITS = ("public", "private", "dev")
GRIDS = ("in-run", "curve")
# The folders every account may write in, /work holding the grade's own folder. A container of an
# image built on Modal can start with them at mode 777, without the sticky bit, and then any account
# may rename or remove what another keeps there.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock", "/work")
# Files of the container that every account may write (Modal's own lock file), where one session
# of the measured account could leave something for the next.
OPEN_FILES = ("/__modal/deps/.lock",)
# Prints each of the given paths that this process is not refused: one it can list (a folder) or
# open (a file), and one that fails in any way other than permission denied, which shows nothing.
READ_PROBE = """
import os, sys
for path in sys.argv[1:]:
    try:
        os.listdir(path) if os.path.isdir(path) else open(path, "rb").close()
    except PermissionError:
        continue
    except OSError:
        pass
    print(path)
"""


class GraderFault(RuntimeError):
    """The grade cannot be trusted or cannot start, and the library has no part in it."""


def prompts_of(folder: Path) -> dict[str, dict]:
    return {prompt["id"]: prompt for prompt in json.loads((folder / "prompts.json").read_text())}


def split_inputs(split: str) -> tuple[dict[str, dict], Path, dict]:
    """The prompts by id, the folder of circuit-tracer's graphs of them, and circuit-tracer's
    numbers, for a split: the dev prompts are the benchmark's own, the others are held out."""
    folder = BENCHMARK / "dev" if split == "dev" else HELD_OUT
    baseline = json.loads((folder / "baseline.json").read_text())
    return prompts_of(folder), folder / "references", baseline


def readable_by(account: Account, paths: list[Path]) -> list[str]:
    """The paths the measured account is not refused when it lists or opens them. A probe that
    does not run at all counts as every path readable, since nothing was shown to be closed."""
    names = [str(path) for path in paths]
    command = as_account([sys.executable, "-I", "-c", READ_PROBE, *names], account)
    probe = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={"PATH": os.defpath},
        check=False,
    )
    return names if probe.returncode != 0 else probe.stdout.split()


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


def close_shared_places() -> str:
    """Give the shared folders the sticky bit and close the container's open files to other
    accounts, before any process of the measured account exists. Neither is reached through a
    link. Returns why that failed, or "" when every shared folder is root's with mode 1777, so
    that the measured account cannot rename what root keeps in one."""
    try:
        for folder in SHARED_FOLDERS:
            status = make_sticky(folder)
            if status is None:
                continue
            if status.st_uid != 0 or stat.S_IMODE(status.st_mode) != 0o1777:
                return f"{folder} is not root's with mode 1777"

        for path in OPEN_FILES:
            try:
                status = os.lstat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(status.st_mode) and not is_read_only(path):
                os.chmod(path, stat.S_IMODE(status.st_mode) & ~0o022)
    except OSError as error:
        return f"a shared folder or file could not be closed: {error}"
    return ""


def grader_problem(
    grid: dict,
    grid_name: str,
    split: str,
    devices: list[str],
    prompts: dict[str, dict],
    references_dir: Path,
) -> str:
    """Why this grade cannot be trusted before it has measured anything, or "" when it can. As
    root it closes the shared places first (`close_shared_places`)."""
    missing = missing_inputs(grid, grid_name, split, devices, prompts, references_dir)
    if missing:
        return f"{len(missing)} missing: {', '.join(missing)}"
    every_prompt = {**prompts_of(BENCHMARK / "dev"), **prompts_of(HELD_OUT)}
    alike = opener_problems(every_prompt, int(grid["first_token_floor"]))
    if alike:
        return f"the prompts do not start apart: {'; '.join(alike)}"
    try:
        account = measured_account()
    except SessionError as error:
        return str(error)
    if account is not None:
        problem = close_shared_places()
        if problem:
            return problem
        held_out = [HELD_OUT, HELD_OUT / "prompts.json", HELD_OUT / "references"]
        readable = readable_by(account, held_out)
        if readable:
            return f"the measured account can read held-out files: {', '.join(readable)}"
    return ""


def machine() -> dict:
    """The grading machine as the grade saw it, kept in report.json only, so a grade that ran on
    different hardware can be told apart: the CPU's model (its name, which a sandbox may hide, and
    its vendor, family, model number and stepping), the flags that change how fast its math runs,
    the CPU count, and the GPU with its driver."""
    cpu_lines = (
        Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
    )

    def field(name: str) -> str:
        """The first CPU's value of one /proc/cpuinfo field, or "" when it has none."""
        values = (line.split(":", 1) for line in cpu_lines if ":" in line)
        return next((value.strip() for key, value in values if key.strip() == name), "")

    model = field("model name")
    kind = " ".join(
        f"{label} {field(name)}"
        for label, name in (
            ("vendor", "vendor_id"),
            ("family", "cpu family"),
            ("model", "model"),
            ("stepping", "stepping"),
        )
    )
    flags = field("flags").split()
    wanted = (
        "avx2",
        "fma",
        "avx_vnni",
        "avx512f",
        "avx512_bf16",
        "avx512_vnni",
        "avx512_fp16",
        "amx_bf16",
        "amx_tile",
    )
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        gpu = ""
    return {
        "cpu_model": model,
        "cpu_kind": kind,
        "cpu_flags": [flag for flag in wanted if flag in flags],
        "cpus": os.cpu_count(),
        "gpu": gpu,
    }


def fail(verdict: dict, gate: str, message: str) -> None:
    """Fail a gate, keeping its first failure."""
    if verdict["gates"][gate]["ok"]:
        verdict["gates"][gate] = {"ok": False, "message": message[:1500]}


def write(verdict: dict, baseline: dict, out_dir: Path, started: float, results: bool) -> None:
    """report.json always, and with `results` reward.json and report.txt."""
    verdict["grade_seconds"] = round(time.monotonic() - started, 1)
    verdict["valid"] = all(gate["ok"] for gate in verdict["gates"].values())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(verdict, indent=1) + "\n")
    if not results:
        return
    values = reward(verdict, baseline)
    text = render(verdict, baseline)
    (out_dir / "report.txt").write_text(text)
    (out_dir / "reward.json").write_text(json.dumps(values) + "\n")
    print(text)


def main() -> int:
    environment = os.environ
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=GRIDS, default=environment.get("LAT_GRID", "in-run"))
    parser.add_argument("--src", type=Path, default=Path("/app/lat"))
    parser.add_argument("--split", choices=SPLITS, default=environment.get("LAT_SPLIT", "public"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--devices", default=",".join(DEVICES))
    parser.add_argument(
        "--baseline",
        action="store_true",
        default=environment.get("LAT_BASELINE", "") == "1",
        help="grade circuit-tracer itself",
    )
    parser.add_argument("--no-warm", action="store_true", help="skip reading the model files first")
    args = parser.parse_args()
    out_dir = args.out_dir or Path(environment.get("LOG_DIR", "/logs/verifier"))
    devices = [device for device in args.devices.split(",") if device]
    cache = Path(environment.get("HF_HUB_CACHE", "/arx/models/hf/hub"))

    started = time.monotonic()
    grid = json.loads((BENCHMARK / "grid.json").read_text())
    prompts, references_dir, baseline = split_inputs(args.split)
    source, package = (BENCHMARK, "baseline") if args.baseline else (args.src, "lat")
    verdict: dict = {
        "split": args.split,
        "grid": args.grid,
        "library": "circuit-tracer" if args.baseline else str(args.src),
        "gates": {gate: {"ok": True, "message": ""} for gate in GATES},
        "devices": {},
        "machine": machine(),
    }

    problem = grader_problem(grid, args.grid, args.split, devices, prompts, references_dir)
    if problem:
        verdict["grader_error"] = problem
        write(verdict, baseline, out_dir, started, results=False)
        raise GraderFault(problem)

    problem = library_problem(source, package)
    if problem:
        fail(verdict, "build", problem)
        write(verdict, baseline, out_dir, started, results=True)
        return 0

    if not args.no_warm:
        warmed_bytes, warm_seconds = warm_page_cache(cache)
        verdict["warm_cache"] = {"bytes": warmed_bytes, "seconds": round(warm_seconds, 1)}

    scratch = Path(
        tempfile.mkdtemp(prefix="grade-", dir="/work" if Path("/work").is_dir() else None)
    )
    scratch.chmod(0o755)
    try:
        tree = readable_copy(source, scratch)
        for device in devices:
            work = scratch / f"runner-{device}"
            work.mkdir()
            work.chmod(0o777)
            record: dict = {}
            verdict["devices"][device] = record
            session_started = time.monotonic()
            try:
                measure_device(
                    device,
                    tree,
                    package,
                    work,
                    grid,
                    args.grid,
                    args.split,
                    prompts,
                    references_dir,
                    record,
                    cache,
                )
            finally:
                record["session_seconds"] = round(time.monotonic() - session_started, 1)
    except ImportFailure as failure:
        fail(verdict, failure.gate, str(failure))
    except SessionError as error:
        verdict["grader_error"] = str(error)[-3000:]
        write(verdict, baseline, out_dir, started, results=False)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    record_failures(verdict)
    write(verdict, baseline, out_dir, started, results=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
