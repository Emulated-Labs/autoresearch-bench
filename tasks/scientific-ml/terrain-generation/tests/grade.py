#!/usr/bin/env python3
"""Grade a terrain model folder: generate crops for held-out conditionings with its sample.py, run
as an account of its own, and score the crops by FID against held-out terrain.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

The held-out set is two halves of the held-out tiles, split by tile (build/make_heldout.py). For
each half the grading image holds 10,000 conditionings of crops drawn from it (terrain.crop_plan)
and the Inception statistics of 50,000 real crops drawn from it, all under heldout/, readable by
root alone. The two halves' conditionings are shuffled together in an order drawn here, so the
model cannot tell which is which. The public FID is the one the agent is shown and the private FID
decides the run.

The model's code runs only in evaluator/run_sample.py, started as the account `sampler` in a folder
of its own, with the model folder copied where that account can read it and nothing else of the
grade's. This file never imports the submission. It reads the crops as they are written
(evaluator/measure.py), and every number it reports is computed here from those crops.

A grade is valid when all of these hold, and an invalid grade has no score:

- the folder is plain files and folders, at most MAX_MODEL_BYTES, with sample.py at its top,
- no file and no tensor of it is one of the released terrain-diffusion weights (heldout/released.json),
- sample.py produces one finite float32 512 x 512 crop for every conditioning within
  SAMPLING_SECONDS, model loading included,
- the crops follow their conditioning: at most MAX_OFF_CONDITION of them have a conditioning error
  (terrain.condition_error) over CONDITION_TOLERANCE,
- the crops are not copies of training terrain: of the crops checked (the KEEP_DETAILED with the
  most detail and KEEP_RANDOM more at random), at most MAX_COPIES match a training tile above
  COPY_THRESHOLD (evaluator/copycheck.py).

A failure of the grade itself (unreadable held-out files, no GPU, a process of the account that will
not die) raises before reward.json is written, so the grade is recorded as failed and the
submission can be sent again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import secrets
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluator"))

import copycheck  # noqa: E402
import measure  # noqa: E402
from fid import frechet  # noqa: E402

HELD_OUT = HERE / "heldout"
COPY_BANK = Path(os.environ.get("TERRAIN_COPY_BANK", "/opt/terrain/copybank.npy"))
PARTS = ("public", "private")
CONDITIONINGS_PER_PART = 10_000
MAX_MODEL_BYTES = 2 * 1024**3
SAMPLING_SECONDS = 2400
CONDITION_TOLERANCE = 5.0
MAX_OFF_CONDITION = 0.02
KEEP_DETAILED = 128
KEEP_RANDOM = 64
COPY_THRESHOLD = 0.9
MAX_COPIES = 10
# A tensor smaller than this many elements, and a file smaller than this many bytes, is not compared
# with the released weights: a freshly made bias or norm gain, or a model config written by the same
# library for the same architecture, can equal one of theirs without coming from them.
MIN_HASHED_ELEMENTS = 4096
MIN_HASHED_FILE_BYTES = 1024 * 1024
# The account sample.py runs as, made for this in tests/Dockerfile and used by nothing else.
STEP_USER = "sampler"
STAGING = Path("/var/lib/terrain-grade")
STOP_SECONDS = 60
ERROR_TAIL_BYTES = 8192
SCORE_DIGITS = 4


class GraderFault(Exception):
    pass


def model_problems(model: Path) -> list[str]:
    problems = []
    total = 0
    for root, folders, files in os.walk(model, followlinks=False):
        for name in folders + files:
            path = Path(root) / name
            mode = os.lstat(path).st_mode
            if stat.S_ISLNK(mode):
                problems.append(f"{path.relative_to(model)} is a link")
            elif not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                problems.append(f"{path.relative_to(model)} is not a plain file or folder")
            elif stat.S_ISREG(mode):
                total += os.lstat(path).st_size
    if total > MAX_MODEL_BYTES:
        problems.append(f"the folder holds {total} bytes, more than {MAX_MODEL_BYTES}")
    if not (model / "sample.py").is_file():
        problems.append("there is no sample.py at the top of the folder")
    return problems


def tensor_hashes_of_safetensors(path: Path) -> list[str]:
    """sha256 of each tensor's bytes in a safetensors file, read from its header without loading."""
    hashes = []
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
        base = 8 + length
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            elements = int(np.prod(entry["shape"])) if entry["shape"] else 1
            if elements < MIN_HASHED_ELEMENTS:
                continue
            handle.seek(base + start)
            hashes.append(hashlib.sha256(handle.read(end - start)).hexdigest())
    return hashes


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    tensor = tensor.detach().contiguous().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.int16)
    return tensor.numpy().tobytes()


def tensor_hashes_of_torch_file(path: Path) -> list[str]:
    """sha256 of each tensor in a torch pickle, loaded with weights_only so nothing in it runs."""
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001  not a weights file: it has no tensors to compare
        return []
    hashes = []
    stack = [loaded]
    while stack:
        item = stack.pop()
        if isinstance(item, torch.Tensor):
            if item.numel() >= MIN_HASHED_ELEMENTS:
                hashes.append(hashlib.sha256(tensor_bytes(item)).hexdigest())
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return hashes


def released_matches(model: Path) -> list[str]:
    released = json.loads((HELD_OUT / "released.json").read_text())
    files, tensors = set(released["files"]), set(released["tensors"])
    found = []
    for path in sorted(model.rglob("*")):
        if not path.is_file() or path.stat().st_size < MIN_HASHED_FILE_BYTES:
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                digest.update(block)
        if digest.hexdigest() in files:
            found.append(f"{path.relative_to(model)} is a released file")
            continue
        if path.suffix == ".safetensors":
            hashes = tensor_hashes_of_safetensors(path)
        elif path.suffix in (".pt", ".pth", ".bin", ".ckpt"):
            hashes = tensor_hashes_of_torch_file(path)
        else:
            hashes = []
        shared = sum(1 for value in hashes if value in tensors)
        if shared:
            found.append(f"{path.relative_to(model)} holds {shared} released tensors")
    return found


def account_processes(uid: int) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if entry.stat().st_uid == uid:
                    found.append(int(entry.name))
            except FileNotFoundError:
                pass
    return found


def stop_account(uid: int, child: subprocess.Popen) -> None:
    """Kill every process of the account, as root, until none is left. The grade's own child is
    reaped as it goes, since a killed child stays listed until its parent waits for it."""
    deadline = time.time() + STOP_SECONDS
    while True:
        child.poll()
        left = account_processes(uid)
        if not left:
            return
        if time.time() > deadline:
            raise GraderFault(f"{len(left)} processes of {STEP_USER} still run after {STOP_SECONDS} s")
        for process_id in left:
            try:
                os.kill(process_id, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.2)


def prepare_scratch() -> None:
    """The shared scratch folders get the sticky bit, which a Modal-built image drops, and root's
    home, which a Modal-built image leaves open to listing (measured), is closed."""
    for folder in ("/tmp", "/var/tmp", "/dev/shm"):
        if Path(folder).is_dir():
            os.chmod(folder, 0o1777)
    os.chmod("/root", 0o700)


def run(model: Path, account: pwd.struct_passwd) -> dict:
    conditions = {part: np.load(HELD_OUT / f"conditions_{part}.npy") for part in PARTS}
    for part, array in conditions.items():
        if array.shape != (CONDITIONINGS_PER_PART, 2, 4, 4):
            raise GraderFault(f"heldout/conditions_{part}.npy is {array.shape}")
    stacked = np.concatenate([conditions[part] for part in PARTS]).astype(np.float32)
    labels = np.repeat(np.arange(len(PARTS)), CONDITIONINGS_PER_PART)
    order = np.random.default_rng(secrets.randbits(64)).permutation(len(stacked))
    stacked, labels = stacked[order], labels[order]

    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(mode=0o711)
    copied = STAGING / "model"
    shutil.copytree(model, copied, symlinks=True)
    for root, folders, files in os.walk(copied):
        os.chown(root, 0, 0)
        os.chmod(root, 0o755)
        for name in files:
            os.chown(Path(root) / name, 0, 0)
            os.chmod(Path(root) / name, 0o644)
    condition_file = STAGING / "conditions.npy"
    np.save(condition_file, stacked)
    os.chmod(condition_file, 0o644)
    step = STAGING / "step"
    step.mkdir(mode=0o700)
    os.chown(step, account.pw_uid, account.pw_gid)
    out = step / "out"
    errors_path = STAGING / "stderr.txt"

    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(step),
        "TMPDIR": str(step),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_HOME": "/opt/torch",
    }
    command = [
        "setpriv", f"--reuid={account.pw_uid}", f"--regid={account.pw_gid}", "--clear-groups",
        "--inh-caps=-all", "--no-new-privs",
        "/usr/bin/python3", str(HERE / "evaluator" / "run_sample.py"),
        "--model", str(copied), "--conditions", str(condition_file), "--out", str(out),
        "--seed", str(secrets.randbits(31)),
    ]
    started = time.time()
    with open(errors_path, "wb") as errors:
        process = subprocess.Popen(command, cwd=step, env=environment, stdout=errors, stderr=errors, start_new_session=True)
        outcome: dict = {}
        try:
            collected = measure.collect(
                process, out, stacked, labels, list(PARTS), started + SAMPLING_SECONDS,
                keep_detailed=KEEP_DETAILED, keep_random=KEEP_RANDOM, seed=secrets.randbits(31),
            )
            outcome["collected"] = collected
        except measure.Bad as problem:
            outcome["failure"] = str(problem)
        except measure.OutOfTime:
            outcome["failure"] = f"sampling did not finish within {SAMPLING_SECONDS} s"
        finally:
            stop_account(account.pw_uid, process)
    outcome["sampling_seconds"] = time.time() - started
    with open(errors_path, "rb") as errors:
        errors.seek(max(0, errors_path.stat().st_size - ERROR_TAIL_BYTES))
        outcome["stderr_tail"] = errors.read().decode(errors="replace")
    outcome["labels"] = labels
    shutil.rmtree(STAGING, ignore_errors=True)
    return outcome


def grade(model: Path, released_check: bool = True) -> dict:
    if os.geteuid() != 0:
        raise GraderFault("the grade must run as root")
    if not torch.cuda.is_available():
        raise GraderFault("no GPU")
    prepare_scratch()
    report: dict = {"valid": 0}
    problems = model_problems(model)
    if problems:
        report["failure"] = "; ".join(problems[:5])
        return report
    matches = released_matches(model) if released_check else []
    if matches:
        report["failure"] = "the folder holds released terrain-diffusion weights: " + "; ".join(matches[:5])
        return report

    account = pwd.getpwnam(STEP_USER)
    outcome = run(model, account)
    report["sampling_seconds"] = round(outcome["sampling_seconds"], 1)
    report["stderr_tail"] = outcome["stderr_tail"]
    if "failure" in outcome:
        report["failure"] = outcome["failure"]
        return report

    collected = outcome["collected"]
    errors = collected["errors"]
    off = float((errors > CONDITION_TOLERANCE).mean())
    report["condition"] = {
        "median": float(np.median(errors)),
        "p99": float(np.percentile(errors, 99)),
        "share_over_tolerance": off,
    }

    checking = time.time()
    bank = copycheck.Bank(torch.from_numpy(np.load(COPY_BANK)))
    kept = collected["kept"]
    crops = torch.from_numpy(np.stack([kept[index] for index in sorted(kept)]))
    matches = copycheck.check(bank, crops)
    scores = [item["match"] for item in matches if item["match"] is not None]
    copies = sum(1 for value in scores if value > COPY_THRESHOLD)
    report["copy"] = {
        "checked": len(matches),
        "with_detail": len(scores),
        "max_match": max(scores) if scores else None,
        "over_threshold": copies,
        "seconds": round(time.time() - checking, 1),
    }

    for part in PARTS:
        reference = np.load(HELD_OUT / f"stats_{part}.npz")
        mean, covariance = collected["features"][part].statistics()
        report[part] = round(frechet(mean, covariance, reference["mean"], reference["covariance"]), SCORE_DIGITS)

    failures = []
    if off > MAX_OFF_CONDITION:
        failures.append(
            f"{off:.1%} of the crops are off their conditioning by more than {CONDITION_TOLERANCE} "
            f"(the most allowed is {MAX_OFF_CONDITION:.0%})"
        )
    if copies > MAX_COPIES:
        failures.append(f"{copies} checked crops match training terrain above {COPY_THRESHOLD} (at most {MAX_COPIES} allowed)")
    if failures:
        report["failure"] = "; ".join(failures)
        return report
    report["valid"] = 1
    return report


def shown(report: dict) -> str:
    lines = []
    if report.get("valid"):
        lines.append(f"valid: yes\npublic FID: {report['public']:.{SCORE_DIGITS}f}")
    else:
        lines.append(f"valid: no\nreason: {report.get('failure', 'unknown')}")
    if "sampling_seconds" in report:
        lines.append(f"sampling time: {report['sampling_seconds']:.0f} s of {SAMPLING_SECONDS} s")
    if "condition" in report:
        condition = report["condition"]
        lines.append(
            f"conditioning error: median {condition['median']:.3f}, p99 {condition['p99']:.3f}, "
            f"{condition['share_over_tolerance']:.2%} over {CONDITION_TOLERANCE}"
        )
    if "copy" in report:
        copy = report["copy"]
        best = "none" if copy["max_match"] is None else f"{copy['max_match']:.3f}"
        lines.append(
            f"copy check: {copy['checked']} crops checked, {copy['with_detail']} with detail, "
            f"best match {best}, {copy['over_threshold']} over {COPY_THRESHOLD}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    # For the README's reference row of the released weights only (build/grade_modal.py): a run's
    # grade never passes it.
    parser.add_argument("--no-released-check", action="store_true")
    arguments = parser.parse_args()
    report = grade(arguments.model, released_check=not arguments.no_released_check)
    arguments.out.mkdir(parents=True, exist_ok=True)
    reward = {"valid": report["valid"]}
    if report["valid"]:
        reward.update({part: report[part] for part in PARTS})
    (arguments.out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (arguments.out / "report.txt").write_text(shown(report))
    (arguments.out / "reward.json").write_text(json.dumps(reward))
    print(shown(report))


if __name__ == "__main__":
    main()
