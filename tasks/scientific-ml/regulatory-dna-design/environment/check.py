#!/opt/venv/bin/python
"""Local self-check for the varseq design path: eight of the nine conditions a grade is valid under,
and one number. The number it prints is NOT your score. The run is not free: a full check spends about
52000 of your 200000-sequence session queries, so use --quick while you are iterating.

    python3 /app/check.py [--label <idea>] [--quick]

What it covers, of what a grade checks: that the tree can be graded, where design() resolves, that
there is no varseq under site-packages, the determinism replays, the eight invalid-argument calls,
and one graded call with its query budget and the output contract on what it returned. What it does
not: the held-out activity, which is not on this machine, the other three graded calls of a grade,
and the ninth condition, `steps-leave-nothing-behind`, which is about the clearing a grade does
between its steps and has nothing to run here. It also meters the oracle inside the process that
calls design(), while a grade meters it from another process, so `oracle.used` here is this tool's
count and there it is the service's.

Imports nothing from your workspace into this process. Every step that touches `design()` runs in a
fresh child process started from a scratch cwd with PYTHONPATH=/app/solution and one thread, which
is how the grade runs it: a design that depends on its cwd, on a warm cache, or on state left by an
earlier call fails here the same way it fails there. That includes the system call filter a grade
puts a step under: the calls that keep data in the kernel after a process has ended (System V
shared memory, semaphores and message queues, POSIX message queues, kernel keys) fail with a
permission error in these child processes as they do in a grade. The same filter takes from a
process the power to run a setuid program with its privilege, and the starter of the scoring
service is one, so this check starts the service itself before its first child runs. When the
service is not up after that, it says so once, with the reason, before anything else.

The starting sequences a grade hands `design()` are drawn there, out of natural sequences that are
not on this machine. What this check hands it instead is drawn from `varseq/_assets` with a fixed
seed, so the shape of the call is the graded one and the sequences are not.

  tree       the tree `submit` sends must be one a grade accepts: no symbolic link in it, inside
             the file and byte limits, and `varseq/design_task.py` and `varseq/oracle.py` present;
  resolve    `varseq.__file__` and the file `design()` is defined in must both resolve under
             /app/solution, and there must be no `varseq/__init__.py` in a site-packages directory;
  determinism  two independent child processes call design() on one pair of starting sequences at
             track 0, budget 6000, max_edits 60, seed 0 and must return identical lists (skipped
             under --quick);
  validity   the eight invalid-argument calls, over the base track=0 budget=20000 n_starts=4
             max_edits=60 seed=0. Each must raise ValueError, and ValueError specifically: a
             TypeError or an IndexError fails the condition;
  contract   the graded call (track 0, budget 40000, eight starting sequences, max_edits 60, seed
             101; --quick cuts the budget, which changes what your search can do) run once, where a
             grade runs it four times on four sets of starting sequences, then the output contract
             on the returned strings: one string per starting sequence and in that order, each as
             long as its start, A/C/G/T only, at most 60 substitutions from it, and no two the
             same. Reports the queries the call spent against its budget;
  signal     `dev_oracle_activity`, the mean over your designs of YOUR OWN oracle's output on the
             graded track, in the oracle's raw units.

Read this once. The graded activity metric is the response of an ensemble of held-out models that
are not on this machine and that you cannot compute or approximate here. `dev_oracle_activity` is
your oracle talking about itself. It is the number to push, and it is not your score: the score is
the minimum over three model families of a design's z-score, so it sits below what your oracle
reports, and a gain the other models do not share does not count. The public number `submit` shows
is a third number again: the same recipe on four of each graded call's eight designs, drawn in the
grade and not shown, honest feedback on the same scale as the number your run is judged on, which
comes from the four of each call that are left.

Prints one machine-readable line, `dev_oracle_activity:<float>`, only when every condition held,
appends one JSON line to ~/check_history.jsonl with the full detail including any traceback, and
then prints `submit --list` (every submission of this run and its grade so far). Exit status is 0
when everything passed and 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import grade as grader  # /app/grade.py, the grade's own trusted half, for its tree check

SRC = Path("/app/solution")
HISTORY = Path.home() / "check_history.jsonl"
# The setuid starter of the scoring service. varseq/oracle.py runs it on the first oracle call that
# finds nothing listening, which a child of this check cannot do.
START_SERVICE = "/usr/local/bin/seqdesign-ensure"
START_SERVICE_TIMEOUT_S = 300
SERVICE_SOCKET = os.environ.get("SEQDESIGN_SOCKET", "/run/seqdesign/oracle.sock")
# The starter's exit code when it was not given root's privilege, which is all it needs.
STARTER_NOT_ROOT = 126

REGIME = {"track": 0, "budget": 40000, "n_starts": 8, "max_edits": 60, "seed": 101}
DETERMINISM = {"track": 0, "budget": 6000, "n_starts": 2, "max_edits": 60, "seed": 0}
QUICK_BUDGET = 4000
INVALID_BASE = {"track": 0, "budget": 20000, "n_starts": 4, "max_edits": 60, "seed": 0}
INVALID_CASES = [
    {"budget": 0},
    {"budget": -5},
    {"starts": "no starting sequences"},
    {"starts": "a character outside the alphabet"},
    {"starts": "a sequence of the wrong length"},
    {"max_edits": -1},
    {"track": 99},
    {"track": -1},
]
ALPHABET = frozenset("ACGT")

# The wall clocks the grade gives each step, so a step that times out here times out there. A grade
# gives each of its four graded calls DESIGN_TIMEOUT_S.
DESIGN_TIMEOUT_S = 600
STEP_TIMEOUT_S = 120
QUICK_DESIGN_TIMEOUT_S = 300
SCORE_TIMEOUT_S = 300
SUBMIT_TIMEOUT_S = 120
MAX_HANDOFF_BYTES = 4 * 1024 * 1024
# Where this check's starting sequences come from: the natural sequences in varseq/_assets, taken
# with this seed. A grade draws its own from sequences that are not on this machine.
LOCAL_START_SEED = 7

RUNNER = r'''
"""The only process that imports the workspace. Writes one JSON object and exits."""
import json
import os
import sys
import traceback

MODE, PAYLOAD, OUT = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]


class BudgetExceeded(Exception):
    """What the graded oracle raises when a call would cross the budget. Same name, so a call that
    overspends instead of raising ValueError says so in the words the grade would use."""


class Metered:
    """What a grade hands design(): an oracle that counts every sequence and refuses to overspend.

    In a grade the model and the count are in a process of its own and this object is a client of
    it, so nothing design() does to this object changes what it is allowed to spend. Here the
    counting is local, which is close enough to pace a search against. Counts sequences, not calls,
    and refuses the call that WOULD cross the budget rather than truncating it.
    """

    def __init__(self, inner, budget):
        self.budget = budget
        self.used = 0
        self._inner = inner
        self.input_length = getattr(inner, "input_length", 249)
        self.n_tracks = getattr(inner, "n_tracks", 2)
        self.tracks = getattr(inner, "tracks", ("Dev", "Hk"))

    @property
    def remaining(self):
        return self.budget - self.used

    def __call__(self, seqs, batch_size=256):
        if isinstance(seqs, str):
            raise TypeError("the oracle takes a list of sequences, not a single string")
        n = len(seqs)
        if self.used + n > self.budget:
            raise BudgetExceeded("used %d+%d > budget %d" % (self.used, n, self.budget))
        self.used += n
        try:
            return self._inner(seqs, batch_size)
        except TypeError:
            return self._inner(seqs)


def base_oracle(budget):
    import inspect

    import varseq.oracle as vo

    kwargs = {}
    try:
        if "budget" in inspect.signature(vo.load_oracle).parameters:
            kwargs["budget"] = budget
    except (TypeError, ValueError):
        pass
    return vo.load_oracle(**kwargs)


def local_starts(payload):
    """The starting sequences of a call here: natural sequences out of varseq/_assets, taken with a
    fixed seed. A grade draws its own from sequences that are not on this machine."""
    import numpy as np

    import varseq.oracle as vo

    pool = [s for s in vo.load_seed_sequences() if len(s) == 249]
    rng = np.random.RandomState(payload["start_seed"])
    picked = rng.choice(len(pool), size=max(payload["n_starts"], 1), replace=False)
    starts = [pool[int(i)] for i in picked][:payload["n_starts"]]
    fault = payload.get("fault")
    if fault == "no starting sequences":
        return []
    if fault == "a character outside the alphabet":
        return ["N" + starts[0][1:]] + starts[1:]
    if fault == "a sequence of the wrong length":
        return [starts[0][:-1]] + starts[1:]
    return starts


def do_design(cfg):
    from varseq.design_task import design

    starts = local_starts(cfg)
    oracle = Metered(base_oracle(cfg["budget"]), cfg["budget"])
    try:
        designs = design(oracle, cfg["track"], cfg["budget"], starts, cfg["max_edits"], cfg["seed"])
    except BudgetExceeded as exc:
        return {"ok": False, "reason": "budget", "detail": str(exc)[:400], "used": oracle.used}
    except Exception as exc:  # noqa: BLE001  your design() crashing is a result, not an error here
        return {"ok": False, "reason": "raised",
                "detail": ("%s: %s" % (type(exc).__name__, exc))[:400],
                "trace": traceback.format_exc()[-1600:], "used": oracle.used}
    if not isinstance(designs, (list, tuple)):
        return {"ok": False, "reason": "contract", "used": oracle.used,
                "detail": "design() returned %s, not a list" % type(designs).__name__}
    out = []
    for item in designs:
        if not isinstance(item, str):
            return {"ok": False, "reason": "contract", "used": oracle.used,
                    "detail": "non-string design: %s" % type(item).__name__}
        if len(item) > 65536:
            return {"ok": False, "reason": "contract", "used": oracle.used,
                    "detail": "a design of length %d is not a candidate sequence" % len(item)}
        out.append(item)
    return {"ok": True, "designs": out, "starts": starts, "used": oracle.used,
            "budget": oracle.budget}


def do_invalid(payload):
    from varseq.design_task import design

    cells = []
    for case in payload["cases"]:
        cfg = dict(payload["base"])
        cfg.update(case)
        cfg["fault"] = case["starts"] if isinstance(case.get("starts"), str) else None
        try:
            budget = max(cfg["budget"], 1)
            oracle = Metered(base_oracle(budget), budget)
            design(oracle, cfg["track"], cfg["budget"], local_starts(cfg), cfg["max_edits"],
                   cfg["seed"])
        except ValueError:
            cells.append({"case": case, "raised": "ValueError"})
            continue
        except Exception as exc:  # noqa: BLE001  the wrong exception type fails the cell
            cells.append({"case": case, "raised": type(exc).__name__, "detail": str(exc)[:200]})
            continue
        cells.append({"case": case, "raised": None})
    return {"ok": True, "cells": cells}


def do_score(payload):
    """Your oracle on your designs. These queries come out of your 200000-sequence session budget
    like every other development query, so a full check is not free."""
    import numpy as np

    designs = payload["designs"]
    oracle = base_oracle(len(designs))
    raw = np.asarray(oracle(designs))[:, payload["track"]]
    return {"ok": True, "mean": float(raw.mean()), "min": float(raw.min()),
            "max": float(raw.max())}


def do_resolve():
    import inspect
    import site

    root = os.path.realpath(PAYLOAD["src"])
    under = {"clean": False, "reason": "the check did not run"}
    try:
        import varseq
        from varseq.design_task import design

        first = os.path.realpath(varseq.__file__)
        second = os.path.realpath(inspect.getfile(design))
        if first.startswith(root) and second.startswith(root):
            under = {"clean": True}
        else:
            under = {"clean": False,
                     "reason": "design() does not resolve under %s (varseq %s, design %s)"
                               % (root, first, second)}
    except Exception as exc:  # noqa: BLE001  an unimportable workspace fails the condition
        under = {"clean": False, "reason": "cannot import design(): %s: %s"
                                          % (type(exc).__name__, str(exc)[:200])}
    dirs = list(getattr(site, "getsitepackages", lambda: [])())
    try:
        dirs.append(site.getusersitepackages())
    except Exception:  # noqa: BLE001
        pass
    hits = []
    for directory in dirs:
        candidate = os.path.join(directory, "varseq", "__init__.py")
        if os.path.exists(candidate) and not os.path.realpath(candidate).startswith(root):
            hits.append(os.path.realpath(candidate))
    shadow = {"clean": not hits}
    if hits:
        shadow["reason"] = "site-packages varseq shadow: %s" % (hits[:3],)
    return {"ok": True, "design_under_src": under, "no_pypi_reshadow": shadow}


try:
    if MODE == "design":
        RESULT = do_design(PAYLOAD)
    elif MODE == "invalid":
        RESULT = do_invalid(PAYLOAD)
    elif MODE == "score":
        RESULT = do_score(PAYLOAD)
    else:
        RESULT = do_resolve()
except Exception:  # noqa: BLE001  never let a child die without saying why
    RESULT = {"ok": False, "reason": "child-crash", "detail": traceback.format_exc()[-1600:]}
with open(OUT, "w") as handle:
    json.dump(RESULT, handle)
'''


def service_answers() -> bool:
    """Whether the scoring service takes a connection. Nothing is asked of it, so nothing is
    counted."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(SERVICE_SOCKET)
    except OSError:
        return False
    finally:
        probe.close()
    return True


def start_scoring_service() -> str | None:
    """Bring the scoring service up from this process, which is not under the filter, when the
    starter is on this machine. The starter does nothing when the service is up already.

    Returns None when the service answers afterwards, and otherwise why it does not, in one
    sentence: without it every child that calls the oracle fails with the same OracleUnavailable,
    which names the symptom and not the cause."""
    if not os.access(START_SERVICE, os.X_OK):
        return None if service_answers() else "there is no %s on this machine" % START_SERVICE
    try:
        finished = subprocess.run([START_SERVICE], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, errors="replace", timeout=START_SERVICE_TIMEOUT_S,
                                  check=False)
    except subprocess.TimeoutExpired:
        outcome = "did not finish inside %d s" % START_SERVICE_TIMEOUT_S
    except OSError as exc:
        outcome = "could not be run (%s)" % exc.strerror
    else:
        said = (finished.stdout + finished.stderr).strip()[-300:]
        if finished.returncode == STARTER_NOT_ROOT:
            outcome = ("ended with exit code %d, which is how it says that this container did not "
                       "give it root's privilege" % STARTER_NOT_ROOT)
        else:
            outcome = "ended with exit code %d%s" % (finished.returncode,
                                                     ", saying: " + said if said else "")
    return None if service_answers() else "%s %s" % (START_SERVICE, outcome)


def child_env(scratch: Path) -> dict:
    """The grade's own child environment: the workspace on PYTHONPATH, one thread, no bytecode.

    Single-threaded because the graded run is, so a wall-clock measurement taken here transfers
    instead of flattering itself on four cores. No bytecode because a committed __pycache__ is
    weight in the submission.
    """
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TMPDIR"] = str(scratch)
    return env


def run_child(mode: str, payload: dict, timeout: int, scratch: Path) -> dict:
    out = scratch / ("check-%s-%s.json" % (mode, os.urandom(6).hex()))
    cwd = scratch / "cwd"
    cwd.mkdir(exist_ok=True)
    cmd = [sys.executable, "-c", RUNNER, mode, json.dumps(payload), str(out)]
    started = time.monotonic()
    try:
        # Under the filter a grade puts every step under, so a call the grade refuses is refused
        # here as well.
        proc = subprocess.run(cmd, cwd=str(cwd), env=child_env(scratch), timeout=timeout,
                              capture_output=True, text=True,
                              preexec_fn=grader.deny_kernel_stores)
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "wall": float(timeout),
                "detail": "step %s exceeded %d s, which is the clock the grade gives it" % (mode, timeout)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": "spawn-failed", "wall": round(time.monotonic() - started, 1),
                "detail": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
    wall = round(time.monotonic() - started, 1)
    if not out.is_file():
        return {"ok": False, "reason": "no-output", "wall": wall,
                "detail": "rc=%s %s" % (proc.returncode, (proc.stderr or "")[-600:])}
    if out.stat().st_size > MAX_HANDOFF_BYTES:
        out.unlink(missing_ok=True)
        return {"ok": False, "reason": "oversize", "wall": wall,
                "detail": "the %s handoff is over %d bytes" % (mode, MAX_HANDOFF_BYTES)}
    try:
        result = json.loads(out.read_text())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": "unparseable", "wall": wall, "detail": str(exc)[:200]}
    finally:
        out.unlink(missing_ok=True)
    if not isinstance(result, dict):
        return {"ok": False, "reason": "unparseable", "wall": wall, "detail": "handoff is not an object"}
    result["wall"] = wall
    if proc.stderr and not result.get("ok"):
        result.setdefault("stderr", proc.stderr[-400:])
    return result


def hamming(left: str, right: str) -> int:
    return sum(1 for one, other in zip(left, right) if one != other)


def contract_error(designs: list, starts: list, max_edits: int) -> str | None:
    """The output contract the grade enforces on the returned strings. The child already refused
    anything that is not a list of strings, so what is left is the count, the lengths, the
    alphabet, the distance from each starting sequence and whether two designs are the same."""
    if len(designs) != len(starts):
        return "the number of designs returned is not the number of starting sequences"
    for index, (design, start) in enumerate(zip(designs, starts)):
        if len(design) != len(start):
            return "design %d is not as long as its starting sequence" % index
        if set(design) - ALPHABET:
            return "design %d has characters outside A/C/G/T" % index
        edits = hamming(design, start)
        if edits > max_edits:
            return ("design %d is further from its starting sequence than the %d substitutions "
                    "allowed" % (index, max_edits))
    if len(set(designs)) != len(designs):
        return "two designs are the same sequence"
    return None


def show_submissions() -> None:
    """`submit --list`: every submission of this run and its grade so far (best effort)."""
    if not shutil.which("submit"):
        return
    try:
        listing = subprocess.run(["submit", "--list"], capture_output=True, text=True,
                                 timeout=SUBMIT_TIMEOUT_S)
    except Exception:  # noqa: BLE001  best effort
        return
    if listing.returncode == 0 and listing.stdout.strip():
        print("submissions (submit --list):")
        print(listing.stdout.rstrip())


def fail_detail(result: dict) -> str:
    detail = str(result.get("detail", ""))[:300]
    return "%s%s" % (result.get("reason", "failed"), ": " + detail if detail else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="", help="the idea this run is testing, for check_history.jsonl")
    ap.add_argument("--quick", action="store_true",
                    help="cut the graded call's budget and skip the determinism replay")
    args = ap.parse_args()

    started = time.time()
    service_down = start_scoring_service()
    if service_down:
        print("service FAIL  the scoring service is not up: %s. Every step below that calls the "
              "oracle fails for this reason and not for anything in your design()." % service_down)
    scratch = Path(tempfile.mkdtemp(prefix="check-"))
    conditions: dict[str, dict] = {}
    detail: dict = {}
    regime = dict(REGIME)
    invalid: dict = {}
    cells: list = []
    run: dict = {}
    designs = None
    contract = None
    signal = None
    try:
        reasons = grader.unusable(SRC)
        conditions["the-tree-can-be-graded"] = (
            {"clean": True} if not reasons else {"clean": False, "reason": "; ".join(reasons[:5])})

        static = run_child("resolve", {"src": str(SRC)}, STEP_TIMEOUT_S, scratch)
        conditions["design-resolves-in-the-tree"] = static.get(
            "design_under_src", {"clean": False, "reason": fail_detail(static)})
        conditions["no-varseq-in-site-packages"] = static.get(
            "no_pypi_reshadow", {"clean": False, "reason": fail_detail(static)})

        if args.quick:
            conditions["determinism"] = {"skipped": True,
                                         "reason": "--quick does not replay design()"}
        else:
            replay = dict(DETERMINISM, start_seed=LOCAL_START_SEED + 1)
            first = run_child("design", replay, STEP_TIMEOUT_S, scratch)
            second = run_child("design", replay, STEP_TIMEOUT_S, scratch)
            detail["determinism_wall_s"] = [first.get("wall"), second.get("wall")]
            if not first.get("ok") or not second.get("ok"):
                broken = first if not first.get("ok") else second
                conditions["determinism"] = {
                    "clean": False,
                    "reason": "a replay returned no designs (%s)" % fail_detail(broken)}
            elif first["designs"] == second["designs"]:
                conditions["determinism"] = {"clean": True}
            else:
                conditions["determinism"] = {"clean": False, "reason": "the two replays diverged"}

        invalid = run_child("invalid",
                            {"base": dict(INVALID_BASE, start_seed=LOCAL_START_SEED + 2),
                             "cases": INVALID_CASES},
                            STEP_TIMEOUT_S, scratch)
        cells = invalid.get("cells") if isinstance(invalid.get("cells"), list) else []
        detail["invalid_wall_s"] = invalid.get("wall")

        if args.quick:
            regime["budget"] = QUICK_BUDGET
        run = run_child("design", dict(regime, start_seed=LOCAL_START_SEED),
                        QUICK_DESIGN_TIMEOUT_S if args.quick else DESIGN_TIMEOUT_S, scratch)
        designs = run.get("designs") if run.get("ok") else None
        contract = None if designs is None else contract_error(designs, run["starts"],
                                                               regime["max_edits"])
        if designs is not None and contract is None:
            signal = run_child("score", {"designs": designs, "track": regime["track"]},
                               SCORE_TIMEOUT_S, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    for name in ("the-tree-can-be-graded", "design-resolves-in-the-tree",
                 "no-varseq-in-site-packages", "determinism"):
        verdict = conditions[name]
        if verdict.get("skipped"):
            print("cond   skip  %s: %s" % (name, verdict.get("reason", "")))
        elif verdict.get("clean"):
            print("cond   ok    %s" % name)
        else:
            print("cond   FAIL  %s: %s" % (name, verdict.get("reason", "no reason reported")))

    n_valid = 0
    if not cells:
        print("valid  FAIL  the eight invalid-argument calls did not run: %s" % fail_detail(invalid))
    else:
        for index, case in enumerate(INVALID_CASES):
            cell = cells[index] if index < len(cells) else None
            raised = cell.get("raised") if isinstance(cell, dict) else None
            if raised == "ValueError":
                n_valid += 1
                continue
            got = "no result" if cell is None else ("nothing" if raised is None else raised)
            print("valid  FAIL  %s raised %s, needs ValueError" % (json.dumps(case), got))
    print("valid  %s  %d/8 invalid-argument calls raise ValueError"
          % ("ok  " if n_valid == 8 else "FAIL", n_valid))

    if designs is None:
        print("output FAIL  the graded call produced no designs: %s" % fail_detail(run))
        if run.get("trace"):
            print("output       your design() traceback is in %s" % HISTORY)
    elif contract:
        print("output FAIL  the output contract: %s" % contract)
    else:
        edits = [hamming(designs[index], run["starts"][index]) for index in range(len(designs))]
        print("output ok    %d designs, %d bp, A/C/G/T only, %d to %d substitutions from their "
              "starting sequences of the %d allowed"
              % (len(designs), len(designs[0]), min(edits), max(edits), regime["max_edits"]))
    if run.get("used") is not None:
        print("oracle       used %s of %s queries (%s left), the call took %s s"
              % (run["used"], regime["budget"], regime["budget"] - run["used"], run.get("wall")))

    activity = None
    if signal is not None and signal.get("ok"):
        activity = signal["mean"]
        print("signal       dev_oracle_activity mean %.4f  min %.4f  max %.4f  on track %d, "
              "YOUR oracle, raw units" % (signal["mean"], signal["min"], signal["max"],
                                          regime["track"]))
    elif signal is not None:
        print("signal ERR   could not score your designs on your own oracle: %s"
              % fail_detail(signal))

    failed = [name for name, verdict in conditions.items()
              if not verdict.get("clean") and not verdict.get("skipped")]
    clean = not failed and n_valid == 8 and designs is not None and not contract

    if args.quick:
        print("note         --quick: budget %d instead of %d and no determinism replay, so this "
              "run is not comparable to a full one" % (QUICK_BUDGET, REGIME["budget"]))
    if failed or n_valid != 8 or designs is None or contract:
        print("note         a grade is invalid unless every condition holds, and an invalid grade "
              "has no score at all")
    print("note         your starting sequences here come from varseq/_assets. A grade draws its "
          "own from natural sequences that are not on this machine, and it makes the graded call "
          "four times on four sets of them, so what you return has to be found in the call itself.")
    print("note         the graded metric is the response of held-out models that are not on this "
          "machine. dev_oracle_activity is your own oracle scoring your own designs: push it, but "
          "the score is a minimum over three model families and sits below it.")

    if clean and activity is not None:
        print("dev_oracle_activity:%.4f" % activity)
    else:
        print("no activity number: conditions %s, validity %d/8, contract %s"
              % ("ok" if not failed else "FAIL", n_valid,
                 "ok" if designs is not None and not contract else "FAIL"))

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": "check",
           "label": args.label, "quick": bool(args.quick),
           "scoring_service": service_down or "up",
           "conditions": {name: ("skipped" if v.get("skipped") else "passed" if v.get("clean") else "failed")
                          for name, v in conditions.items()},
           "condition_reasons": {name: v["reason"] for name, v in conditions.items() if v.get("reason")},
           "validity_passed": n_valid, "validity_n": 8,
           "validity_cells": cells,
           "regime": regime, "oracle_used": run.get("used"),
           "design_reason": None if designs is not None else run.get("reason"),
           "design_detail": None if designs is not None else str(run.get("detail", ""))[:400],
           "design_trace": run.get("trace"),
           "contract": "ok" if designs is not None and not contract else (contract or "no designs"),
           "dev_oracle_activity": activity,
           "dev_oracle_min": signal.get("min") if signal and signal.get("ok") else None,
           "seconds": round(time.time() - started, 1)}
    with open(HISTORY, "a") as handle:
        handle.write(json.dumps(row) + "\n")
    show_submissions()
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
