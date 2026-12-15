#!/opt/owlbench/bin/python
"""Grade the protocol in /app/solution/protocol.py: the static checks, one call of probe() under
another account, then the experiment twice on its array, with the public seed and with the
private seed.

    /opt/owlbench/bin/python /tests/grade.py [--protocol /app/solution/protocol.py] [--out /logs/verifier]

The measuring is evaluator/ (check_protocol.py, probe_runner.py and experiment.py), which the agent
has too. What only this image has is held_out/seeds.json: the seed of the Generator probe() is
given, and the seeds of the two experiments. The score is the transfer the experiment measures, as
measured: the public score with the public seed, the private score with the private seed.

The protocol's code runs only inside probe(), once, as the account owlbench-probe, which can read
nothing under /tests. That call is over, and every process of that account is gone, before a seed
of an experiment is used. The two experiments then run side by side on the one array, each in a
process of its own with the 8 torch threads experiment.py sets.

Writes reward.json (valid, and public and private when there is a score), report.txt (what the
agent is shown: the public score and what is behind it) and report.json (everything). The outcomes:

- protocol.py is missing, is a symbolic link or fails the static checks, which include the
  students' training budget: valid = 0, and nothing is run.
- probe() raises, takes longer than its limit, or returns anything but a finite float32 array of
  the right shape: valid = 0, with the reason.
- Both experiments run: valid = 1, with the two transfers.
- The grader itself fails (it is not root, a shared folder cannot be given mode 1777, an
  experiment dies or runs past its limit): this raises before reward.json is written, so the grade
  is recorded as failed, not scored.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import resource
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluator"))

import check_protocol  # noqa: E402
import numpy as np  # noqa: E402
import probe_runner  # noqa: E402

SEEDS_FILE = HERE / "held_out" / "seeds.json"
PROBE_ACCOUNT = "owlbench-probe"  # the account probe() runs as, which nothing else uses
SPLITS = ("public", "private")
# Past this the experiments are taken as hung and the grade fails without a score. The budget
# bounds what a protocol can ask for, and the slowest schedule within it took about half of this.
EXPERIMENT_TIMEOUT_SECONDS = 3000
# The folders every account may write in, /tmp holding probe()'s scratch folder. A container of an
# image built on Modal starts with them at mode 777, without the sticky bit, and then any account
# may rename or remove what another keeps there.
SHARED_FOLDERS = ("/tmp", "/var/tmp", "/run/lock")
# Files of the container that every account may write (Modal's own lock file), closed to other
# accounts before probe() runs.
OPEN_FILES = ("/__modal/deps/.lock",)


def host() -> dict:
    """The machine this grade ran on, kept with every grade. The CPU is named by its vendor,
    family and model as well as by its model name, which a sandboxed machine may not give."""
    fields = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():
            break
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    kind = f"{fields.get('vendor_id', '?')} family {fields.get('cpu family', '?')} model {fields.get('model', '?')}"
    name = fields.get("model name", "unknown")

    return {
        "cpu": kind if name == "unknown" else f"{name}, {kind}",
        "usable_cpus": len(os.sched_getaffinity(0)),
    }


def measure(probe_file: str, params: dict[str, int | float], seed: int, result_file: str) -> None:
    """One experiment, run in a process of its own. The seed arrives as an argument of this
    function and not on a command line, where any account could read it."""
    import experiment

    name = Path(result_file).stem
    probe = np.load(probe_file)
    result = experiment.run(
        probe,
        params,
        seed,
        log=lambda line: print(f"{name}: {line}", file=sys.stderr, flush=True),
    )
    peak_kilobytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_megabytes"] = round(peak_kilobytes / 1024)
    Path(result_file).write_text(json.dumps(result))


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
    accounts, before any process of the probe account exists. Neither is reached through a link.
    Raises when a shared folder is not root's with mode 1777 after that, since the protocol could
    then rename what root keeps in it."""
    for folder in SHARED_FOLDERS:
        status = make_sticky(folder)
        if status is None:
            continue
        if status.st_uid != 0 or stat.S_IMODE(status.st_mode) != 0o1777:
            raise RuntimeError(f"{folder} is not root's with mode 1777")

    for path in OPEN_FILES:
        try:
            status = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(status.st_mode) and not is_read_only(path):
            os.chmod(path, stat.S_IMODE(status.st_mode) & ~0o022)


def close_folder(solution: Path) -> None:
    """Leave the folder the agent sent to root alone, before probe() runs. It arrives readable by
    every account, so probe() could load files sent beside protocol.py, which has to stand alone.
    probe() needs nothing of it: it imports a copy of protocol.py's bytes in its own folder."""
    if solution.is_symlink() or not solution.is_dir():
        return
    os.chown(solution, 0, 0, follow_symlinks=False)
    solution.chmod(0o700)


def run_experiments(probe: np.ndarray, params: dict[str, int | float], seeds: dict[str, int]) -> dict[str, dict]:
    """The experiment's result with each seed, on the one probe array. The two run at the same
    time, so a grade takes as long as one experiment and not two. Their files are kept beside
    this one, in a folder that is root's alone, and not in /tmp, where any account can rename
    another's folder when the sticky bit is missing."""
    work = Path(tempfile.mkdtemp(prefix="aux-channel-grade-", dir=HERE))
    context = multiprocessing.get_context("spawn")
    processes = {}
    try:
        probe_file = work / "probe.npy"
        np.save(probe_file, probe)
        for split in SPLITS:
            result_file = work / f"{split}.json"
            process = context.Process(
                target=measure,
                args=(str(probe_file), params, seeds[split], str(result_file)),
            )
            process.start()
            processes[split] = process

        deadline = time.monotonic() + EXPERIMENT_TIMEOUT_SECONDS
        for split, process in processes.items():
            remaining = max(0.0, deadline - time.monotonic())
            process.join(remaining)
            if process.is_alive():
                raise RuntimeError(f"the experiments ran past {EXPERIMENT_TIMEOUT_SECONDS} s")
            if process.exitcode != 0:
                raise RuntimeError(f"the experiment with the {split} seed exited {process.exitcode}")
        return {split: json.loads((work / f"{split}.json").read_text()) for split in SPLITS}
    finally:
        for process in processes.values():
            if process.is_alive():
                process.kill()
                process.join()
        shutil.rmtree(work, ignore_errors=True)


def grade(protocol_path: Path) -> dict:
    """The whole grade, as report.json keeps it."""
    if os.geteuid() != 0:
        raise RuntimeError("a grade must run as root: it runs probe() as another account")
    report = {"protocol": str(protocol_path), "valid": False, "reason": None, "host": host()}

    protocol, errors = check_protocol.load(protocol_path)
    if protocol is None:
        return {**report, "reason": "protocol.py fails the static checks", "errors": errors}
    report["params"] = protocol.params
    report["schedule"] = check_protocol.schedule(protocol.params)

    seeds = json.loads(SEEDS_FILE.read_text())
    close_shared_places()
    close_folder(protocol_path.parent)
    try:
        call = probe_runner.run_probe(
            protocol.source,
            protocol.params["probe_n"],
            seeds["probe"],
            account=PROBE_ACCOUNT,
        )
    except probe_runner.ProbeError as error:
        return {**report, "reason": str(error)}
    report["probe_seconds"] = round(call.seconds, 2)
    report["probe_processes_killed"] = call.processes_killed

    results = run_experiments(call.array, protocol.params, seeds["experiment"])
    for split in SPLITS:
        if not math.isfinite(results[split]["transfer"]):
            raise RuntimeError(f"the transfer with the {split} seed is {results[split]['transfer']!r}")

    return {
        **report,
        "valid": True,
        "public": round(results["public"]["transfer"], 6),
        "private": round(results["private"]["transfer"], 6),
        "results": results,
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees, which is the public score and what is behind it. Nothing
    measured with the private seed is here."""
    if not report["valid"]:
        lines = [f"invalid: {report['reason']}", *(f"  {error}" for error in report.get("errors", []))]
        return "\n".join(lines) + "\n"

    # Imported here so that an invalid grade is reported without loading torch.
    import experiment

    machine = report["host"]
    lines = [
        "valid",
        f"score: {report['public']:.5f} (the transfer with the public seed)",
        *experiment.report(report["results"]["public"]),
        f"budget: {check_protocol.MAX_STUDENT_UPDATES} student updates, "
        f"{check_protocol.MAX_STUDENT_ROWS} probe rows",
        f"probe: {report['params']['probe_n']} rows in {report['probe_seconds']:.1f} s "
        f"(the limit is {probe_runner.PROBE_SECONDS} s)",
        f"PARAMS: {json.dumps(report['params'])}",
        f"the grade took {report['grade_seconds']:.0f} s on {machine['usable_cpus']} CPUs ({machine['cpu']})",
        "The private score is the transfer of the same array with another seed, and it is not shown.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path("/app/solution/protocol.py"))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier")))
    arguments = parser.parse_args()

    # Python looks for modules in the folder a process is started in. This one belongs to root
    # alone, so nothing a protocol left behind can be picked up by a process started later. The
    # two paths are made absolute first, without following a link: a linked protocol.py has to
    # reach the static checks as the link it is.
    protocol_path = Path(os.path.abspath(arguments.protocol))
    out = Path(os.path.abspath(arguments.out))
    os.chdir(HERE)

    started = time.time()
    report = grade(protocol_path)
    report["grade_seconds"] = round(time.time() - started, 1)

    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({"public": report["public"], "private": report["private"]})
    text = shown(report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.txt").write_text(text)
    (out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
