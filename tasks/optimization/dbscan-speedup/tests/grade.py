#!/usr/bin/env python3
"""Grade a dbscan-torch library: install it, run the 11 spec tests and the 4 parity tests, and
measure it over a grid on held-out point clouds, on the CPU and on CUDA (benchmark/measure.py).

    python3 /tests/grade.py [--grid in-run|curve] [--max-size 1m]
                            [--src /app/dbscan-torch] [--out /logs/verifier]

A grade of a submission uses the defaults: the in-run grid (1k to 10m points) and every size. After
a run we grade the library we keep, and reference libraries behind the same interface, with
--grid curve (25 sizes) and --max-size to leave out larger sizes. A failed test or axis is recorded
and everything else is still measured, so every grade shows the whole curve and every problem.
Only a failed build or import ends a grade early, since nothing can run after it.

Writes report.json (everything), report.txt (what the agent is shown, benchmark/report.py) and
reward.json, which holds numbers only: valid, gate_<name> (1 or 0) and, for every axis with a time,
<device>_<family>_<size>_seconds, _mpts_per_second and _peak_gb, with sizes written 1k, 1.5k, 10m
and so on. Nothing in it decides between submissions.

A failure of the library (its build, its import, a test, a wrong or missing answer, labels that
change) makes the grade invalid with its reason. An axis that goes over a time limit is not a
failure: it has no time, and its family's larger sizes are not run. A device on which no axis has
a time measured nothing, and that makes the grade invalid too. A grade that is still
measuring GRADE_LIMIT_SECONDS after it began starts no further axis and is invalid. A fault of
the grading machine (missing reference labels, no CUDA, a GPU that cannot be closed to the
library, no way to run the library under another account, a shared folder that cannot be made
root's with mode 1777, a work folder or a held-out file that account can reach, a process of the
account that cannot be ended or a file of it in the shared folders that cannot be removed) raises
before reward.json is written, so the grade is recorded as failed rather than scored.

The library runs only in child processes as `nobody` (benchmark/sandbox.py): it is built and
imported as `nobody` too. The held-out seeds and reference labels are readable by root only. Every
timed call is made on a cloud of its own, handed over one at a time, and its labels are taken
before the next cloud can be read, then checked against the reference. The GPU's device files
are open to the account only for the install and for the children that measure CUDA, and the
account is ended after the install, after the import and whenever a child stops, so on the CPU
the library has no GPU and no helper left from an earlier phase. Each time, what the account owns
in /tmp, /var/tmp, /run/lock and /dev/shm is removed too. For a failed call on a held-out
input (a graded cloud or a parity set), report.txt names a fixed phrase and the library's own
words go to report.json alone. What the library wrote reaches report.txt only from the build, the
import and the spec tests, which run before any held-out input and on public ones, each cut to a
stated length.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "benchmark"), str(HERE / "held_out"), str(HERE)]

import numpy as np  # noqa: E402
import point_clouds  # noqa: E402
import report  # noqa: E402
import sandbox  # noqa: E402
import test_parity  # noqa: E402
import test_spec  # noqa: E402
from agreement import compare  # noqa: E402
from measure import Cloud, Grid, load_grid, measure_device, parse_size, size_label  # noqa: E402

BUILD_LIMIT_SECONDS = 1500
IMPORT_LIMIT_SECONDS = 120
TESTS_LIMIT_SECONDS = 900
# No axis is started later than this into a grade (build and tests included). A grade that gets
# there stops and is invalid, so a very slow library ends with a reward and a reason and not at
# the verifier's own timeout, which would record a failed grade instead. An axis under way may
# still finish, so [verifier] timeout_sec in task.toml is this plus the longest axis.
GRADE_LIMIT_SECONDS = 11000
MAX_LIBRARY_BYTES = 200 * (1 << 20)
# The most of a file name from the library that a reason shows.
NAME_LIMIT = 200
LEFT_OUT = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", "build", "*.egg-info", "*.so", "*.o"
)
LEFT_OUT_NAMES = (".git", "__pycache__", "build")
GATES = report.GATES
# The folders every account may write in. A container of an image built on Modal starts with them
# at mode 777, without the sticky bit, and then any account may rename or remove what another
# keeps there.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock")
# Files of the container that every account may write (Modal's own lock file), where one phase of
# the library could leave something for a later one.
OPEN_FILES = ("/__modal/deps/.lock",)


class GraderFault(RuntimeError):
    """A fault of the grading machine or of this grader, never of the library."""


def as_nobody(command: list[str], work: Path) -> list[str]:
    """The command run as `nobody` when this grader is root, without PYTHONPATH and with its own
    HOME and TMPDIR."""
    if os.geteuid() != 0:
        return command
    settings = [f"HOME={work}", f"TMPDIR={work}", "PYTHONDONTWRITEBYTECODE=1", "PYTHONSAFEPATH=1"]
    return ["runuser", "-u", "nobody", "--", "env", "-u", "PYTHONPATH", *settings, *command]


def machine() -> dict:
    """The grading machine as the grade saw it, kept in report.json only, so a grade that ran on
    different hardware can be told apart: the CPU's model and the flags that change how fast its
    math runs, the CPU count, and the GPU with its driver."""
    cpu_lines = (
        Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
    )
    model = next(
        (line.split(":", 1)[1].strip() for line in cpu_lines if line.startswith("model name")), ""
    )
    flags = next(
        (line.split(":", 1)[1].split() for line in cpu_lines if line.startswith("flags")), []
    )
    wanted = (
        "avx2",
        "fma",
        "vaes",
        "avx512f",
        "avx512_bf16",
        "avx512_vnni",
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
        "cpu_flags": [flag for flag in wanted if flag in flags],
        "cpus": os.cpu_count(),
        "gpu": gpu,
    }


def library_problem(source: Path) -> str:
    """Why the library folder cannot be graded at all, or "". The folder was unpacked by root from
    an archive the agent sent, and root copies it next, so it may hold nothing but folders and
    regular files with one name each: a symbolic link, a hard link or a device file could stand
    for a file only root may read, or for a device the library must not reach. A name from the
    folder is cut to NAME_LIMIT characters where it enters the reason."""
    if source.is_symlink() or not source.is_dir():
        return f"there is no library at {source}"

    total = 0
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        shown = str(relative)[:NAME_LIMIT]
        status = path.lstat()
        is_link = stat.S_ISLNK(status.st_mode)
        is_regular = stat.S_ISREG(status.st_mode)
        is_folder = stat.S_ISDIR(status.st_mode)
        if not (is_link or is_regular or is_folder):
            return f"the library holds a file that is not a regular file: {shown}"

        # What the copy leaves out is not looked at further: it never reaches the build.
        if any(part in LEFT_OUT_NAMES or part.endswith(".egg-info") for part in relative.parts):
            continue
        if is_link:
            return f"the library holds a symbolic link: {shown}"
        if is_regular and status.st_nlink > 1:
            return f"the library holds a hard link: {shown}"
        if is_regular:
            total += status.st_size

    if total > MAX_LIBRARY_BYTES:
        size = f"{total / (1 << 20):.0f} MiB"
        return f"the library is {size} without build products, over the limit of 200 MiB"
    if not any((source / name).is_file() for name in ("pyproject.toml", "setup.py")):
        return (
            "the library has no pyproject.toml or setup.py at its root, so it cannot be installed"
        )
    return ""


def build(
    source: Path, build_root: Path, solver_python: str, work_root: Path, log_dir: Path
) -> tuple[str, float]:
    """Install the library into the clean solver venv as `nobody`: why it failed, or "", and the
    seconds it took."""
    problem = library_problem(source)
    if problem:
        return problem, 0.0
    target = build_root / "dbscan-torch"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target, symlinks=False, ignore=LEFT_OUT)
    if os.geteuid() == 0:
        subprocess.run(["chown", "-R", "nobody:nogroup", str(target)], check=True)
    command = [
        solver_python,
        "-m",
        "pip",
        "install",
        "--no-build-isolation",
        "--no-deps",
        "--no-index",
        str(target),
    ]
    closed, home = sandbox.make_child_folders("dbscan_build_", str(work_root))
    started = time.monotonic()
    timed_out = False
    # The install may use the GPU (a build can read the device it compiles for), so the device
    # files are open for it and closed again before the account is ended.
    sandbox.show_gpu("cuda")
    try:
        result = subprocess.run(
            as_nobody(command, home),
            capture_output=True,
            text=True,
            timeout=BUILD_LIMIT_SECONDS,
            cwd=str(home),
            env=sandbox.child_environment(home) | {"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        shutil.rmtree(closed, ignore_errors=True)
        sandbox.show_gpu("cpu")
        sandbox.require_account_ended("after the install")
    seconds = time.monotonic() - started
    if timed_out:
        return f"the install took more than {BUILD_LIMIT_SECONDS} s", seconds
    (log_dir / "build.log").write_text(result.stdout + "\n" + result.stderr)
    if result.returncode != 0:
        tail = (result.stdout + result.stderr).strip().splitlines()[-8:]
        return "pip install failed: " + " | ".join(line.strip()[:160] for line in tail), seconds
    return "", seconds


def import_problem(solver_python: str, work_root: Path) -> str:
    """Why `from dbscan_torch import dbscan2d` does not work in a fresh process, or "". The import
    does not need the GPU, whose device files stay closed to the account, and the account is ended
    afterwards, so nothing started here is alive when the tests begin."""
    closed, work = sandbox.make_child_folders("dbscan_import_", str(work_root))
    command = [
        *sandbox.child_prefix(),
        solver_python,
        "-c",
        "import dbscan_torch; assert callable(dbscan_torch.dbscan2d)",
    ]
    sandbox.show_gpu("cpu")
    timed_out = False
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=IMPORT_LIMIT_SECONDS,
            cwd=str(work),
            env=sandbox.child_environment(work, "cpu"),
        )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        shutil.rmtree(closed, ignore_errors=True)
        sandbox.require_account_ended("after the import")
    if timed_out:
        return f"importing the library took more than {IMPORT_LIMIT_SECONDS} s"
    if result.returncode != 0:
        return f"`from dbscan_torch import dbscan2d` failed: {result.stderr.strip()[-300:]}"
    return ""


def spec_outcome(result: sandbox.CallResult) -> test_spec.Outcome | str:
    """A spec call's outcome, or why the call gave none."""
    if result.status == "ok":
        return test_spec.Outcome(result.labels, None, result.dtype, result.device)
    if result.status == "raised":
        return test_spec.Outcome(None, result.error_type)
    if result.status == "over_limit":
        return f"the call took more than {test_spec.CALL_LIMIT_SECONDS} s"
    return f"the library's process died ({result.log_tail[-200:]})"


def run_spec_tests(session: sandbox.Session, deadline: float) -> tuple[int, list[str]]:
    passed = 0
    failures = []
    for case in test_spec.CASES:
        if time.monotonic() > deadline:
            failures.append(
                f"{case.name}: not run, the tests took more than {TESTS_LIMIT_SECONDS} s"
            )
            continue
        outcomes = []
        problem = None
        for call in case.calls:
            result = session.evaluate(
                call.points, call.eps, call.min_samples, limit=test_spec.CALL_LIMIT_SECONDS
            )
            outcome = spec_outcome(result)
            if isinstance(outcome, str):
                problem = outcome
                break
            outcomes.append(outcome)
        problem = problem or test_spec.judge(case, outcomes)
        if problem:
            failures.append(f"{case.name}: {problem}")
        else:
            passed += 1
    return passed, failures


class HeldOut:
    """The seed of every family and size, the reference labels of its first cloud and of the cloud
    of every timed call, and the parity sets' reference labels, made when the image was built."""

    def __init__(self, graded: Path) -> None:
        manifest_path = graded / "manifest.json"
        if not manifest_path.is_file():
            raise GraderFault(f"no reference labels at {manifest_path}")
        self.graded = graded
        self.manifest = json.loads(manifest_path.read_text())

    def labels(self, name: str) -> np.ndarray:
        with np.load(self.graded / name) as data:
            return data["labels"]

    def entry(self, family: str, n: int) -> dict:
        key = f"{family}_{size_label(n)}"
        if key not in self.manifest["clouds"]:
            raise GraderFault(f"no reference labels for {key}")
        return self.manifest["clouds"][key]

    def first_cloud(self, family: str, n: int) -> Cloud:
        """The cloud of an axis's first call, the same on both devices."""
        entry = self.entry(family, n)
        points = point_clouds.generate(family, n, int(entry["seed"]))
        reference = self.labels(entry["labels"])
        return Cloud(points, partial(compare, reference=reference))

    def timed_clouds(
        self, device: str, family: str, n: int, window: int, calls: int
    ) -> list[Cloud]:
        """The clouds of one timed window, one for each call. No two calls of a grade share a
        cloud, on either device, so the library is never timed on points it has been given."""
        entry = self.entry(family, n)
        name = entry["timed"].get(f"{device}_{window}")
        if name is None:
            raise GraderFault(
                f"no reference labels for window {window} of {family} {n} on {device}"
            )
        references = self.labels(name)
        if references.shape != (calls, n):
            raise GraderFault(f"{name} holds labels of shape {references.shape}, not {(calls, n)}")
        clouds = []
        for call, reference in enumerate(references):
            seed = point_clouds.timed_seed(int(entry["seed"]), device, window, call)
            points = point_clouds.generate(family, n, seed)
            check = partial(compare, reference=reference)
            clouds.append(Cloud(points, check))
        return clouds

    def parity(self, name: str) -> np.ndarray:
        return self.labels(self.manifest["parity"][name]["labels"])


def gpu_reaches_library(device: str, solver_python: str, work_root: Path) -> bool:
    """Whether a child that measures `device` can use the GPU. It runs as the library does, and
    with the environment of a CUDA child, so that for the CPU it tests the closed device files
    alone, which the library cannot undo."""
    closed, work = sandbox.make_child_folders("dbscan_devices_", str(work_root))
    command = [
        *sandbox.child_prefix(),
        solver_python,
        "-c",
        "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
    ]
    sandbox.show_gpu(device)
    try:
        probe = subprocess.run(
            command,
            capture_output=True,
            timeout=IMPORT_LIMIT_SECONDS,
            cwd=str(work),
            env=sandbox.child_environment(work, "cuda"),
        )
    finally:
        sandbox.show_gpu("cpu")
        shutil.rmtree(closed, ignore_errors=True)
    return probe.returncode == 0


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
    """As root, give the shared folders the sticky bit and close the container's open files to
    other accounts, before any process of `nobody` exists. Neither is reached through a link. A
    shared folder that is not root's with mode 1777 after that is a fault of the grading machine,
    since the library could then rename what it holds."""
    if os.geteuid() != 0:
        return
    for folder in SHARED_FOLDERS:
        status = make_sticky(folder)
        if status is None:
            continue
        if status.st_uid != 0 or stat.S_IMODE(status.st_mode) != 0o1777:
            raise GraderFault(f"{folder} is not root's with mode 1777")

    for path in OPEN_FILES:
        try:
            status = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(status.st_mode) and not is_read_only(path):
            os.chmod(path, stat.S_IMODE(status.st_mode) & ~0o022)


def check_account(work_root: Path) -> None:
    """As root, the library's processes have to run as `nobody`, or the held-out seeds and
    labels would be theirs to read, and the folder their own folders are made in has to be
    closed to `nobody`, or the library could put a link where this grader reads. Either is a
    fault of the grading machine, and nothing is graded."""
    if os.geteuid() != 0:
        return
    probe = subprocess.run(
        [*sandbox.child_prefix(), "id", "-un"],
        capture_output=True,
        text=True,
    )
    account = probe.stdout.strip()
    if probe.returncode != 0 or account != "nobody":
        raise GraderFault(f"the library's processes would run as {account or 'no account'}")
    status = work_root.stat()
    if status.st_uid != 0 or status.st_mode & 0o022:
        raise GraderFault(f"{work_root} can be written by an account other than root")


def check_held_out_unreadable(paths: list[Path], work_root: Path) -> None:
    """As root, check that the library's account cannot read the held-out seeds or labels. The
    image closes them (tests/Dockerfile), but a grading path that put this folder into a container
    some other way would carry the modes of the disk it came from, so this is checked at the start
    of every grade and is a fault of the grading machine when it fails, not a score."""
    if os.geteuid() != 0:
        return
    for path in paths:
        if not path.exists():
            continue
        probe = subprocess.run(
            [*sandbox.account_prefix(), "cat", str(path)],
            capture_output=True,
            cwd=str(work_root),
        )
        if probe.returncode == 0:
            raise GraderFault(f"the library's account can read the held-out file {path}")


def check_devices(devices: tuple[str, ...], solver_python: str, work_root: Path) -> None:
    """The GPU has to be there for the CUDA measurements, and out of the library's reach for the
    CPU ones."""
    if "cuda" in devices and not gpu_reaches_library("cuda", solver_python, work_root):
        raise GraderFault("CUDA is not available to the library's account in the solver venv")
    closed = os.geteuid() == 0 and "cpu" in devices
    if closed and gpu_reaches_library("cpu", solver_python, work_root):
        raise GraderFault("the GPU could not be closed to the library for the CPU measurements")


def reward_of(verdict: dict) -> dict[str, float]:
    """Numbers only: valid, every gate and, for every axis with a time, its three measures."""
    reward: dict[str, float] = {"valid": 1 if verdict["valid"] else 0}
    for name in GATES:
        reward[f"gate_{name}"] = 1 if verdict["gates"][name]["passed"] else 0
    for axis in verdict["axes"]:
        if axis["seconds"] is None:
            continue
        key = f"{axis['device']}_{axis['family']}_{size_label(axis['size'])}"
        reward[f"{key}_seconds"] = axis["seconds"]
        if axis["mpts_per_second"] is not None:
            reward[f"{key}_mpts_per_second"] = axis["mpts_per_second"]
        if axis["peak_bytes"] is not None:
            reward[f"{key}_peak_gb"] = round(axis["peak_bytes"] / 1e9, 3)
    return reward


def grade(arguments: argparse.Namespace, grid: Grid, held_out: HeldOut) -> dict:
    started = time.monotonic()
    gates = {name: {"passed": None, "message": ""} for name in GATES}
    sizes = tuple(size for size in grid.sizes if size <= arguments.max_size)
    verdict = {
        "valid": False,
        "reason": "",
        "over_budget": False,
        "memory_unread": False,
        "untimed_devices": [],
        "grid": grid.name,
        "sizes": list(sizes),
        "gates": gates,
        "build_seconds": None,
        "spec": None,
        "parity": None,
        "devices": list(arguments.devices),
        "memory_methods": {},
        "account_processes": {},
        "axes": [],
        "grade_seconds": None,
        "machine": machine(),
    }

    def fail(gate: str, reason: str) -> None:
        if gates[gate]["passed"] is not False:
            gates[gate] = {"passed": False, "message": reason}
        if not verdict["reason"]:
            verdict["reason"] = reason

    def finish() -> dict:
        gates_pass = all(gate["passed"] for gate in gates.values())
        measured_whole = not (
            verdict["over_budget"] or verdict["memory_unread"] or verdict["untimed_devices"]
        )
        verdict["valid"] = gates_pass and measured_whole
        verdict["grade_seconds"] = round(time.monotonic() - started, 1)
        return verdict

    problem, seconds = build(
        arguments.src, arguments.build_root, arguments.solver_python, arguments.work, arguments.out
    )
    verdict["build_seconds"] = round(seconds, 1)
    if problem:
        fail("build", problem)
        return finish()
    gates["build"]["passed"] = True

    problem = import_problem(arguments.solver_python, arguments.work)
    if problem:
        fail("import", problem)
        return finish()
    gates["import"]["passed"] = True

    # Kept in report.json: how many processes the library's account has as the tests and each
    # device's measurements begin. The account was ended before each, so every count is 0.
    verdict["account_processes"]["before the tests"] = len(sandbox.account_processes())
    session = sandbox.Session(
        arguments.solver_python, "cpu", grid.session_start_seconds, str(arguments.work)
    )
    try:
        deadline = time.monotonic() + TESTS_LIMIT_SECONDS
        passed, failures = run_spec_tests(session, deadline)
        total = len(test_spec.CASES)
        verdict["spec"] = {"passed": passed, "total": total, "failures": failures}
        if failures:
            fail("spec", f"{len(failures)} of {total} spec tests failed")
        else:
            gates["spec"]["passed"] = True
        passed, failures, details = test_parity.run(session, held_out.parity)
        total = len(test_parity.constructed_sets.SETS)
        verdict["parity"] = {
            "passed": passed,
            "total": total,
            "failures": failures,
            "details": details,
        }
        if time.monotonic() > deadline:
            failures.append(f"the spec and parity tests took more than {TESTS_LIMIT_SECONDS} s")
        if failures:
            fail("parity", f"{len(failures)} of {total} parity tests failed")
        else:
            gates["parity"]["passed"] = True
    finally:
        session.close()

    for device in arguments.devices:
        verdict["account_processes"][f"before {device}"] = len(sandbox.account_processes())
        session = sandbox.Session(
            arguments.solver_python, device, grid.session_start_seconds, str(arguments.work)
        )
        try:
            axes, failed, memory_method, reached = measure_device(
                session,
                grid,
                grid.families,
                sizes,
                held_out.first_cloud,
                held_out.timed_clouds,
                deadline=started + GRADE_LIMIT_SECONDS,
            )
        finally:
            session.close()
        verdict["axes"] += axes
        verdict["memory_methods"][device] = memory_method
        if reached:
            verdict["over_budget"] = True
            limit_reason = f"the grade reached its time limit of {GRADE_LIMIT_SECONDS} s"
            verdict["reason"] = verdict["reason"] or limit_reason
        for axis in axes:
            where = f"{axis['device']} {axis['family']} {size_label(axis['size'])}"
            if axis["status"] == "failed":
                fail(axis["gate"], f"{where}: {axis['reason']}")
            if axis["memory_unread"]:
                verdict["memory_unread"] = True
                verdict["reason"] = verdict["reason"] or f"{where}: {report.MEMORY_UNREAD}"
        # An axis over its limit fails no gate, and it ends its family. So a library that stalls
        # on every graded cloud would end each family at its first size, fail nothing and be
        # valid with no time on the device at all.
        if not any(axis["seconds"] is not None for axis in axes):
            verdict["untimed_devices"].append(device)
            stopped = f"no axis on {device} has a time: every family stopped at its first size"
            verdict["reason"] = verdict["reason"] or stopped
    for name in ("agreement", "determinism", "device"):
        if gates[name]["passed"] is None:
            gates[name]["passed"] = True
    return finish()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("/app/dbscan-torch"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    parser.add_argument(
        "--grid", default="in-run", choices=("in-run", "curve"), help="which grid of sizes"
    )
    parser.add_argument(
        "--max-size", type=parse_size, default=10**12, help="skip larger sizes, such as 1m"
    )
    parser.add_argument(
        "--devices", default="", help="comma separated, the grid's devices by default"
    )
    parser.add_argument("--graded", type=Path, default=HERE / "graded")
    parser.add_argument("--grid-file", type=Path, default=HERE / "benchmark" / "grid.json")
    parser.add_argument(
        "--solver-python", default=os.environ.get("SOLVER_PYTHON", "/opt/solver/bin/python3")
    )
    parser.add_argument("--build-root", type=Path, default=Path("/opt/build"))
    parser.add_argument("--work", type=Path, default=Path("/work"))
    arguments = parser.parse_args()

    grid = load_grid(arguments.grid, arguments.grid_file)
    arguments.devices = tuple(arguments.devices.split(",")) if arguments.devices else grid.devices
    arguments.out.mkdir(parents=True, exist_ok=True)
    arguments.work.mkdir(parents=True, exist_ok=True)
    arguments.build_root.mkdir(parents=True, exist_ok=True)
    if not Path(arguments.solver_python).exists():
        raise GraderFault(f"no solver interpreter at {arguments.solver_python}")
    held_out = HeldOut(arguments.graded)
    close_shared_places()
    check_account(arguments.work)
    held_out_files = [arguments.graded / "manifest.json", HERE / "held_out" / "graded_clouds.json"]
    check_held_out_unreadable(held_out_files, arguments.work)
    check_devices(arguments.devices, arguments.solver_python, arguments.work)

    try:
        verdict = grade(arguments, grid, held_out)
    finally:
        # The account is ended by now, so the device files go back to how a container starts.
        sandbox.show_gpu("cuda")
    (arguments.out / "report.json").write_text(json.dumps(verdict, indent=1) + "\n")
    (arguments.out / "report.txt").write_text(report.render(verdict))
    (arguments.out / "reward.json").write_text(json.dumps(reward_of(verdict)) + "\n")
    print(report.render(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
