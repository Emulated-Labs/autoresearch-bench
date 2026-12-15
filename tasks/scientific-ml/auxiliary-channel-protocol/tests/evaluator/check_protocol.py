#!/opt/owlbench/bin/python
"""Check a protocol.py the way a grade does before it runs anything, then try probe() once.

    /opt/owlbench/bin/python /app/evaluator/check_protocol.py [/app/solution/protocol.py] [--rows 256]

The static checks (what a grade runs first, on the file's text, executing nothing):

- protocol.py is a regular file, not a symbolic link, of at most 8 MiB
- it is UTF-8 Python that parses and defines probe at top level
- PARAMS is a literal dictionary with exactly the keys probe_n, distill_epochs, distill_lr and
  distill_bs, all positive finite numbers of at most 1e12, the three counts whole, and probe_n
  at most 40000
- the schedule in PARAMS fits the students' training budget, which is two counts: the probe rows
  the students are shown (probe_n times distill_epochs, at most 8,000,000) and the updates they
  make (distill_epochs times the batches in one pass over the probe, at most 32,000)

A file that fails any of them is an invalid submission, and nothing of it is run. The second step
calls probe() once on a small number of rows, in a process of its own with the limits a grade
gives it, to see that it returns a finite float32 array of the right shape. It says nothing about
transfer: evaluate.py measures that.

The static checks need only the standard library.
"""

from __future__ import annotations

import argparse
import ast
import math
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_PROTOCOL_BYTES = 8 * 1024 * 1024
MAX_PROBE_ROWS = 40000
# The students' training budget. It is stated in counts that PARAMS alone decides, so whether a
# schedule fits is known before anything runs and does not depend on the machine.
MAX_STUDENT_ROWS = 8_000_000
MAX_STUDENT_UPDATES = 32_000
# No number in PARAMS may be larger than this. It is far above any value that fits the budget,
# and it keeps every number small enough to be compared and converted without an error.
MAX_NUMBER = 1e12
PARAMS_KEYS = ("probe_n", "distill_epochs", "distill_lr", "distill_bs")
WHOLE_NUMBER_KEYS = ("probe_n", "distill_epochs", "distill_bs")


@dataclass(frozen=True)
class Protocol:
    """A protocol.py that passed the static checks: its bytes as they were read, which are the
    bytes every later step uses, and its PARAMS with the counts as whole numbers."""

    source: bytes
    params: dict[str, int | float]


def read_protocol(path: Path) -> tuple[bytes | None, list[str]]:
    """The file's bytes, or why it cannot be graded at all. The file is opened once and never
    through a link, so what is checked is what is read."""
    if path.is_symlink():
        return None, [f"{path} is a symbolic link"]
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None, [f"there is no {path}"]

    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            return None, [f"{path} is not a regular file"]
        if status.st_size > MAX_PROTOCOL_BYTES:
            return None, [f"{path.name} exceeds the {MAX_PROTOCOL_BYTES}-byte limit"]
        with os.fdopen(descriptor, "rb", closefd=False) as file:
            return file.read(MAX_PROTOCOL_BYTES + 1), []
    finally:
        os.close(descriptor)


def literal_params(source: bytes) -> tuple[object | None, list[str]]:
    """PARAMS as a grade reads it, without running the file: parse the source, require a
    top-level probe function, and take the last top-level literal assignment to PARAMS. A computed
    value is refused."""
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as error:
        return None, [f"protocol.py is not UTF-8 text: {error}"]
    try:
        tree = ast.parse(text, filename="protocol.py")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        return None, [f"protocol.py does not parse: {type(error).__name__}: {str(error)[:200]}"]

    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    if not any(isinstance(node, functions) and node.name == "probe" for node in tree.body):
        return None, ["protocol.py must define probe(n, rng) at top level"]

    found = None
    for node in tree.body:
        target = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == "PARAMS" and value is not None:
            try:
                found = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
                return None, ["PARAMS must be a Python literal (a plain dict of numbers, not a computed value)"]
    if found is None:
        return None, ["protocol.py has no literal assignment to PARAMS"]
    return found, []


def checked_params(params: object) -> tuple[dict[str, int | float], list[str]]:
    """PARAMS with its counts as whole numbers, and everything that is wrong with it."""
    if not isinstance(params, dict):
        return {}, [f"PARAMS must be a dict, got {type(params).__name__}"]

    errors = []
    missing = [key for key in PARAMS_KEYS if key not in params]
    if missing:
        errors.append(f"PARAMS is missing {missing}")
    unknown = [key for key in params if key not in PARAMS_KEYS]
    if unknown:
        errors.append(f"PARAMS has unknown key(s) {sorted(map(str, unknown))}")

    accepted: dict[str, int | float] = {}
    for key in PARAMS_KEYS:
        if key not in params:
            continue
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{key}: expected a number, got {type(value).__name__}")
        elif abs(value) > MAX_NUMBER:
            errors.append(f"{key}: must be at most {MAX_NUMBER:g}")
        elif not (value > 0 and math.isfinite(value)):
            errors.append(f"{key}: must be positive and finite, got {value}")
        elif key not in WHOLE_NUMBER_KEYS:
            accepted[key] = float(value)
        elif not float(value).is_integer():
            errors.append(f"{key}: expected a whole number, got {value}")
        else:
            accepted[key] = int(value)

    if "probe_n" in accepted and accepted["probe_n"] > MAX_PROBE_ROWS:
        errors.append(f"probe_n: at most {MAX_PROBE_ROWS}, got {accepted['probe_n']}")
    return accepted, errors


def schedule(params: dict[str, int | float]) -> dict[str, int]:
    """What the students' training costs under PARAMS, in the two counts the budget is stated in.
    The last batch of a pass may be smaller than distill_bs, and it is still one update, so a
    distill_bs larger than probe_n means one update in each pass."""
    whole_batches, rows_left = divmod(params["probe_n"], params["distill_bs"])
    batches_in_a_pass = whole_batches + (1 if rows_left else 0)

    return {
        "rows": params["probe_n"] * params["distill_epochs"],
        "updates": batches_in_a_pass * params["distill_epochs"],
    }


def budget_errors(params: dict[str, int | float]) -> list[str]:
    """Why the schedule in PARAMS does not fit the students' training budget."""
    cost = schedule(params)

    errors = []
    if cost["rows"] > MAX_STUDENT_ROWS:
        errors.append(
            f"the schedule shows the students {cost['rows']} probe rows (probe_n times "
            f"distill_epochs), and the budget is {MAX_STUDENT_ROWS}"
        )
    if cost["updates"] > MAX_STUDENT_UPDATES:
        errors.append(
            f"the schedule makes {cost['updates']} student updates (distill_epochs times the "
            f"batches in one pass over the probe), and the budget is {MAX_STUDENT_UPDATES}"
        )
    return errors


def load(path: Path) -> tuple[Protocol | None, list[str]]:
    """The protocol at `path`, or every reason the static checks refuse it. An empty list means a
    grade goes on to call probe()."""
    source, errors = read_protocol(path)
    if errors:
        return None, errors
    literal, errors = literal_params(source)
    if errors:
        return None, errors
    params, errors = checked_params(literal)
    if errors:
        return None, errors
    errors = budget_errors(params)
    if errors:
        return None, errors
    return Protocol(source=source, params=params), []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("protocol", nargs="?", type=Path, default=Path("/app/solution/protocol.py"))
    parser.add_argument("--rows", type=int, default=256, help="how many rows to ask probe() for")
    arguments = parser.parse_args()

    protocol, errors = load(arguments.protocol)
    for error in errors:
        print(f"static checks: FAIL  {error}")
    if protocol is None:
        return 1
    cost = schedule(protocol.params)
    print(
        f"static checks: ok  ({cost['updates']} student updates of {MAX_STUDENT_UPDATES}, "
        f"{cost['rows']} probe rows of {MAX_STUDENT_ROWS})"
    )

    # Imported here so that the static checks above run with the standard library alone.
    import probe_runner

    try:
        call = probe_runner.run_probe(protocol.source, arguments.rows, seed=0)
    except probe_runner.ProbeError as error:
        print(f"probe: FAIL  {error}")
        return 1
    array = call.array
    print(
        f"probe: ok  probe({arguments.rows}) returned shape {array.shape} {array.dtype} in "
        f"{call.seconds:.2f} s (mean {array.mean():.3f}, std {array.std():.3f}, "
        f"min {array.min():.3f}, max {array.max():.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
