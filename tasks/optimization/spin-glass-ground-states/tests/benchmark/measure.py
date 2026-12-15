"""Build the solver and run it on instances the way a grade does: python3 /app/benchmark/measure.py

It builds a copy of /app/solver (build.sh, when there is one), then runs `solve` on instances of
every graded size drawn from --seed, each under its own time limit, and prints the energy per
spin of each and the score, their mean. A preview runs as its caller, with no other account, so
use it only on code you trust. Official grades use a separate account and image (sandbox.py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import stat
import statistics
import sys

from instances import MAX_OUTPUT, PER_SIZE, SIZES, BadSpins, draw, energy, instance_text, parse_spins
from sandbox import MEMORY_BYTES, Account, Limits, SubmissionError, run, work_folder

# The folder that is sent.
MAX_ENTRIES = 2000
MAX_DEPTH = 16
MAX_BYTES = 64 * 1024**2
NAME = re.compile(r"[A-Za-z0-9._+-]+")
NOT_SENT = (".git", "__pycache__")
# The build.
BUILD_SECONDS = 300
BUILD_LIMITS = Limits(address_bytes=8 * 1024**3, file_bytes=512 * 1024**2, processes=256)
BUILT_ENTRIES = 20000
BUILT_BYTES = 1024**3
# Each call.
CALL_LIMITS = Limits(address_bytes=8 * 1024**3, file_bytes=64 * 1024**2, processes=256)
BUILD_LOG_CHARS = 3000
ERROR_CHARS = 2000


def tail(data: bytes, chars: int) -> str:
    return data.decode(errors="replace")[-chars:]


def solver_files(source: Path) -> list[tuple[Path, Path]]:
    """Every folder and regular file of the solver's folder, checked before anything is read: no
    links, hard links or special files, at most MAX_ENTRIES entries MAX_DEPTH deep and MAX_BYTES
    in all, with plain names. A .git or __pycache__ folder is left out, as `submit` leaves it."""
    try:
        info = source.lstat()
    except FileNotFoundError as exc:
        raise SubmissionError("there is no solver folder") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise SubmissionError("the solver folder must be a folder, not a link")
    entries, total = [], 0
    pending = [source]
    while pending:
        folder = pending.pop()
        for entry in sorted(os.scandir(folder), key=lambda item: item.name):
            path = Path(entry.path)
            relative = path.relative_to(source)
            if entry.name in NOT_SENT:
                continue
            if not NAME.fullmatch(entry.name):
                raise SubmissionError("a name in the solver folder has a character other than "
                                      "letters, digits, '.', '_', '+' and '-': %r" % str(relative)[:200])
            entries.append((path, relative))
            if len(entries) > MAX_ENTRIES or len(relative.parts) > MAX_DEPTH:
                raise SubmissionError("the solver folder has more than %d entries or %d levels"
                                      % (MAX_ENTRIES, MAX_DEPTH))
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode):
                raise SubmissionError("the solver folder holds a link or a special file: %s" % relative)
            elif info.st_nlink != 1:
                raise SubmissionError("the solver folder holds a hard link: %s" % relative)
            else:
                total += info.st_size
                if total > MAX_BYTES:
                    raise SubmissionError("the solver folder is over %d MiB" % (MAX_BYTES // 1024**2))
    return entries


def copy_solver(source: Path, target: Path, account: Account | None) -> None:
    """Copy the checked files into `target`, owned by the account, with mode 700 for a folder or
    an executable file and 600 for any other file."""
    entries = solver_files(source)
    target.mkdir(mode=0o700)
    for path, relative in entries:
        destination = target / relative
        if path.is_dir():
            destination.mkdir(mode=0o700)
        else:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream, open(destination, "xb") as copy:
                shutil.copyfileobj(stream, copy)
            os.chmod(destination, 0o700 if os.stat(path).st_mode & 0o100 else 0o600)
    if account is not None:
        for path in [target, *(target / relative for _, relative in entries)]:
            os.chown(path, *account, follow_symlinks=False)


def freeze(tree: Path, account: Account | None) -> dict[str, tuple[int, int]]:
    """Make the built folder read-only and, in a grade, root's, so no call can change what a later
    call runs. Refuses special files and hard links, and a folder over BUILT_ENTRIES entries or
    BUILT_BYTES. Every account's processes are gone when this runs, so nothing changes under it.
    Returns each entry's access and modification times, which reset_times puts back after a
    call."""
    try:
        return _freeze(tree, account)
    except OSError as exc:
        raise SubmissionError("the built solver folder could not be read: %s" % exc.strerror) from None


def _freeze(tree: Path, account: Account | None) -> dict[str, tuple[int, int]]:
    entries, total, pending = [], 0, [tree]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as listing:
            found = list(listing)
        for entry in found:
            info = entry.stat(follow_symlinks=False)
            entries.append((entry.path, info))
            if len(entries) > BUILT_ENTRIES:
                raise SubmissionError("the built solver folder has more than %d entries" % BUILT_ENTRIES)
            if stat.S_ISDIR(info.st_mode):
                pending.append(Path(entry.path))
            elif stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise SubmissionError("the built solver folder holds a hard link: %s"
                                          % Path(entry.path).relative_to(tree))
                total += info.st_size
            elif not stat.S_ISLNK(info.st_mode):
                raise SubmissionError("the built solver folder holds a special file: %s"
                                      % Path(entry.path).relative_to(tree))
    if total > BUILT_BYTES:
        raise SubmissionError("the built solver folder is over %d MiB" % (BUILT_BYTES // 1024**2))
    for path, info in [*entries, (str(tree), tree.lstat())]:
        if stat.S_ISLNK(info.st_mode):
            if account is not None:
                os.lchown(path, 0, 0)
            continue
        if account is not None:
            os.chown(path, 0, 0, follow_symlinks=False)
        executable = stat.S_ISDIR(info.st_mode) or info.st_mode & 0o100
        os.chmod(path, 0o555 if executable else 0o444)
    times = {}
    for path, _ in [*entries, (str(tree), None)]:
        info = os.lstat(path)
        times[path] = (info.st_atime_ns, info.st_mtime_ns)
    return times


def reset_times(times: dict[str, tuple[int, int]]) -> None:
    """Put back the times of the built folder's entries, which a call moves by reading them, so no
    call can mark a file for a later one to find."""
    for path, value in times.items():
        os.utime(path, ns=value, follow_symlinks=False)


def build(source: Path, root: Path, account: Account | None) -> tuple[Path, dict, dict]:
    """Copy the solver into root/solver, run its build.sh there when it has one, and freeze the
    result. Returns the built folder, its times and what the build did."""
    tree = root / "solver"
    root.chmod(0o711)
    copy_solver(source, tree, account)
    detail = dict(build_script=(tree / "build.sh").is_file())
    if detail["build_script"]:
        outcome = run(["bash", "build.sh"], tree, account, b"", BUILD_SECONDS, BUILD_LIMITS, MAX_OUTPUT)
        detail.update(seconds=outcome.seconds, returncode=outcome.returncode,
                      log=tail(outcome.stdout + outcome.stderr, BUILD_LOG_CHARS))
        if outcome.over_memory:
            raise SubmissionError("the build's processes held more than %d GiB of memory together"
                                  % (MEMORY_BYTES // 1024**3))
        if outcome.expired:
            raise SubmissionError("build.sh ran longer than %d seconds" % BUILD_SECONDS)
        if outcome.too_long:
            raise SubmissionError("build.sh wrote more than %d bytes of output" % MAX_OUTPUT)
        if outcome.returncode:
            raise SubmissionError("build.sh failed with exit status %d. The end of its output:\n%s"
                                  % (outcome.returncode, detail["log"]))
    times = freeze(tree, account)
    solve = tree / "solve"
    try:
        info = solve.lstat()
    except FileNotFoundError:
        raise SubmissionError("there is no file named solve in the solver folder after the build") from None
    if not stat.S_ISREG(info.st_mode) or not info.st_mode & 0o100:
        raise SubmissionError("solve must be an executable regular file, not a link or a folder")
    return tree, times, detail


def call(tree: Path, times: dict, size: int, couplings: list[int], seconds: float,
         account: Account | None) -> dict:
    """Run solve on one instance. Returns its energy per spin and seconds, or why it failed."""
    with work_folder(account) as work:
        if account is not None:
            os.chown(work, *account)
        work.chmod(0o700)
        outcome = run([tree / "solve"], work, account, instance_text(size, couplings, seconds),
                      seconds, CALL_LIMITS, MAX_OUTPUT)
    reset_times(times)
    result = dict(seconds=round(outcome.seconds, 4))
    if outcome.over_memory:
        result["error"] = "its processes held more than %d GiB of memory together" % (MEMORY_BYTES // 1024**3)
    elif outcome.expired or outcome.seconds > seconds:
        result["error"] = "it was still running at its limit of %g seconds" % seconds
    elif outcome.too_long:
        result["error"] = "it wrote more than %d bytes on its standard output" % MAX_OUTPUT
    elif outcome.returncode:
        result["error"] = "it exited with status %d" % outcome.returncode
    else:
        try:
            spins = parse_spins(outcome.stdout, size**3)
            result["energy_per_spin"] = energy(size, couplings, spins) / size**3
        except BadSpins as exc:
            result["error"] = "its output is not one spin per site: %s" % exc
    if "error" in result:
        result["stderr"] = tail(outcome.stderr, ERROR_CHARS)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, default=Path("/app/solver"))
    parser.add_argument("--seed", type=int, default=None, help="draws the instances (default: a new one)")
    parser.add_argument("--per-size", type=int, default=PER_SIZE, help="instances of each size (default %(default)s)")
    parser.add_argument("--sizes", default=",".join(str(size) for size, _ in SIZES),
                        help="which graded sizes to run (default %(default)s)")
    args = parser.parse_args()
    seed = secrets.randbits(64) if args.seed is None else args.seed
    wanted = {int(value) for value in args.sizes.split(",")}
    seeds = random.Random(seed)
    rows = []
    with work_folder(None, "solver-") as directory:
        tree, times, detail = build(args.solver.resolve(), directory, None)
        print(json.dumps(dict(build=detail), indent=2), flush=True)
        for size, seconds in SIZES:
            for _ in range(args.per_size):
                instance_seed = seeds.getrandbits(64)
                if size not in wanted:
                    continue
                result = call(tree, times, size, draw(size, instance_seed), seconds, None)
                row = dict(size=size, seed=instance_seed, **result)
                rows.append(row)
                print(json.dumps(row), flush=True)
                if "error" in result:
                    sys.exit("the call failed: %s\n%s" % (result["error"], result.get("stderr", "")))
    by_size = {}
    for row in rows:
        by_size.setdefault(row["size"], []).append(row["energy_per_spin"])
    summary = dict(seed=seed, score=statistics.mean(row["energy_per_spin"] for row in rows),
                   by_size={size: statistics.mean(values) for size, values in by_size.items()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
