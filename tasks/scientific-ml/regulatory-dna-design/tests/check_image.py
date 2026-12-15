"""Checks, while the grading image is built, who can read what in /tests and where the account
that runs a submission's design() can write. A failure fails the build, so an image in which that
account can read the held-out models or the activity model's weights, or write anywhere a grade
does not clear between steps, cannot be produced.

    python3 /tests/check_image.py

Pure Python on purpose: the base image has neither diffutils nor su, and a shell check that needs
a missing program silently does nothing.
"""

from __future__ import annotations

import json
import os
import pwd
import sys
from pathlib import Path

TESTS = Path("/tests")
HELD_OUT = TESTS / "held_out"
# What the unprivileged user that runs design() needs: the code it runs, the grade's constants and
# the client it reaches the oracle service with.
READABLE = ("run_design.py", "score.py", "oracle_client.py")
# The activity model and the code that loads it. A grade serves the model from a process of its
# own, so the user that runs design() must not be able to read either: with the weights it could
# score a sequence without being counted and take gradients through them.
SEALED = ("oracle.pth", "oracle.py", "oracle_server.py")
HIDDEN = ("evaluatorA.pt", "evaluatorB.pt", "evaluatorC.pt", "znorm_stats.json",
          "natural_peaks.npy", "held_out_models.py")
# The folders a grade clears between steps (grade.py's SCRATCH_FOLDERS). Anywhere else the account
# that runs design() can write would be a place to leave something for the next step.
SWEPT = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock")


def readable_by_nobody(path: Path) -> bool:
    """Fork, drop to nobody, try to read one byte."""
    entry = pwd.getpwnam("nobody")
    pid = os.fork()
    if pid == 0:
        try:
            os.setgroups([])
            os.setgid(entry.pw_gid)
            os.setuid(entry.pw_uid)
            with path.open("rb") as handle:
                handle.read(1)
        except BaseException:  # noqa: BLE001
            os._exit(1)
        os._exit(0)
    return os.waitpid(pid, 0)[1] == 0


def writable_folders() -> list[str]:
    """Every folder the account that runs design() can reach and write, walked as that account, so
    a folder inside one it cannot enter does not count."""
    entry = pwd.getpwnam("nobody")
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(read_end)
            os.setgroups([])
            os.setgid(entry.pw_gid)
            os.setuid(entry.pw_uid)
            found = []
            for folder, children, _ in os.walk("/", topdown=True):
                if folder in ("/proc", "/sys"):
                    children[:] = []
                    continue
                if os.access(folder, os.W_OK | os.X_OK):
                    found.append(folder)
            os.write(write_end, json.dumps(found).encode())
        except BaseException:  # noqa: BLE001
            os.write(write_end, b"[]")
        os._exit(0)

    os.close(write_end)
    with os.fdopen(read_end, "rb") as handle:
        body = handle.read()
    os.waitpid(pid, 0)
    return json.loads(body or b"[]")


def main() -> None:
    failures: list[str] = []

    mode = oct(HELD_OUT.stat().st_mode)[-3:]
    if mode != "700":
        failures.append(f"held_out/ is mode {mode}, expected 700")
    if HELD_OUT.stat().st_uid != 0:
        failures.append("held_out/ is not owned by root")

    for name in READABLE:
        if not readable_by_nobody(TESTS / name):
            failures.append(f"the user that runs design() cannot read {name}, which it needs")
    for name in SEALED:
        if readable_by_nobody(TESTS / name):
            failures.append(f"the user that runs design() can read {name}, which makes the query "
                            "count decorative")
    for name in HIDDEN:
        if not (HELD_OUT / name).is_file():
            failures.append(f"held_out/{name} is missing")
        elif readable_by_nobody(HELD_OUT / name):
            failures.append(f"the user that runs design() can read held_out/{name}")
    for name in HIDDEN:
        if (TESTS / name).exists():
            failures.append(f"{name} is outside held_out/, where every user can read it")

    writable = writable_folders()
    elsewhere = [folder for folder in writable if folder not in SWEPT]
    if elsewhere:
        failures.append(f"the user that runs design() can write {elsewhere[:5]}, which a grade "
                        "does not clear between steps")

    if failures:
        for line in failures:
            sys.stderr.write(f"IMAGE CHECK FAILED: {line}\n")
        sys.exit(1)
    print("image ok: the user that runs design() reads the code it runs, neither the activity "
          f"model nor a held-out file, and writes nothing outside {sorted(writable)}")


if __name__ == "__main__":
    main()
