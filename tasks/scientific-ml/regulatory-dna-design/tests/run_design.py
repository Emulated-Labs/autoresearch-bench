"""The untrusted half of a grade: the only process that runs the submission's design().

    python run_design.py --step design|determinism|invalid|resolve --config <file> --out <file>

grade.py starts this as an unprivileged user, with the submitted tree on PYTHONPATH (the folder
named in SUBMITTED_TREE) and the step's configuration in the file given by --config: the arguments
of the call or calls to make, the starting sequences among them, and the socket of the oracle
service. It is deliberately starved:

  * the activity model is neither in this process nor readable on its filesystem. It reaches the
    model through the oracle service, which counts every sequence scored and refuses a call that
    would pass the step's budget,
  * it cannot read the held-out models: held_out/ is readable by root only,
  * it computes no score. It writes the designed sequences to the path grade.py chose, and
    grade.py scores those strings in a process that never imports the submission's code.

That separation is what keeps the score honest. If the submission's code and the held-out models
shared one interpreter, the code could replace the scoring function and return any number it liked.
Nothing this process says is believed beyond the strings it hands back: grade.py drew the starting
sequences, the oracle service counted the queries, and grade.py scores the designs itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
# A design is a sequence, so a returned string longer than this is not a candidate and bounds the
# handoff. The real length check is score.contract_error, which grade.py runs.
MAX_DESIGN_CHARS = 65536


def load_beside(name: str) -> ModuleType:
    """A grader module beside this file, loaded by its path under a private name, so that it and a
    module of the same name in the submitted tree never stand in for each other."""
    spec = importlib.util.spec_from_file_location(f"grader_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLIENT = load_beside("oracle_client")
# This file's folder comes off the import path, so `import oracle_client` inside the submission
# finds the submission's own module or nothing.
sys.path[:] = [entry for entry in sys.path if os.path.realpath(entry) != str(HERE)]


def run_design(call: dict, socket_path: str) -> dict:
    """One call of design() on a metered oracle: the designed strings back, or why there are none.
    Nothing here touches the held-out models and nothing here counts queries."""
    from varseq.design_task import design

    oracle = CLIENT.connect(socket_path)
    try:
        designs = design(oracle, call["track"], call["budget"], call["starts"], call["max_edits"],
                         call["seed"])
    except CLIENT.BudgetExceeded as problem:
        return {"ok": False, "reason": "budget", "exception": type(problem).__name__,
                "detail": str(problem)[:400]}
    except Exception as problem:  # noqa: BLE001  a crashing design is a result, not an error here
        return {"ok": False, "reason": "raised", "exception": type(problem).__name__,
                "detail": f"{type(problem).__name__}: {problem}"[:400]}

    if not isinstance(designs, (list, tuple)):
        return {"ok": False, "reason": "contract",
                "detail": f"design() returned {type(designs).__name__}, not a list"}

    returned = []
    for item in designs:
        if not isinstance(item, str):
            return {"ok": False, "reason": "contract",
                    "detail": f"non-string design: {type(item).__name__}"}
        if len(item) > MAX_DESIGN_CHARS:
            return {"ok": False, "reason": "contract",
                    "detail": f"a design of length {len(item)} is not a candidate sequence"}
        returned.append(item)
    return {"ok": True, "designs": returned}


def run_invalid(cases: list[dict], socket_path: str) -> list[dict]:
    """The eight invalid-argument cells: design() on each invalid call must raise ValueError, and
    ValueError specifically."""
    from varseq.design_task import design

    cells = []
    for case in cases:
        oracle = CLIENT.connect(socket_path)
        try:
            design(oracle, case["track"], case["budget"], case["starts"], case["max_edits"],
                   case["seed"])
        except ValueError:
            cells.append({"raised": "ValueError"})
            continue
        except Exception as problem:  # noqa: BLE001  the wrong exception type drops the cell
            cells.append({"raised": type(problem).__name__, "detail": str(problem)[:200]})
            continue
        cells.append({"raised": None})
    return cells


def design_resolves_under_tree() -> dict:
    """Where varseq and design() came from: both must be inside the submitted tree."""
    import inspect

    tree = os.path.realpath(os.environ["SUBMITTED_TREE"])
    import varseq
    from varseq.design_task import design

    package = os.path.realpath(varseq.__file__)
    function = os.path.realpath(inspect.getfile(design))
    if package.startswith(tree) and function.startswith(tree):
        return {"clean": True}
    return {"clean": False, "reason": "design() does not resolve inside the submitted tree"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True,
                        choices=["design", "determinism", "invalid", "resolve"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()

    configuration = json.loads(Path(arguments.config).read_text())
    try:
        if arguments.step in ("design", "determinism"):
            payload = run_design(configuration["call"], configuration["socket"])
        elif arguments.step == "invalid":
            payload = {"cells": run_invalid(configuration["cases"], configuration["socket"])}
        else:
            payload = {"design_under_tree": design_resolves_under_tree()}
    except Exception:  # noqa: BLE001  a crash here is the submission's doing, not the host's
        payload = {"ok": False, "reason": "step-crash", "detail": traceback.format_exc()[-800:]}

    Path(arguments.out).write_text(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
