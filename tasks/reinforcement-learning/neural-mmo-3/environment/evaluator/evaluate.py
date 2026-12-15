"""Check a policy folder and score it on a bank of worlds, the way a grade does.

    python3 /app/evaluator/evaluate.py [<policy folder>] [--bank <bank folder>] [--workers N]
                                       [--steps N] [--out <file.json>]

The policy folder defaults to /app/model and the bank to the public bank (/app/data/public). With
--check it only checks the folder, the way the grader reads it, and plays nothing. --steps plays
shorter episodes (4096 steps, the default, is what a grade plays), and --workers sets how many
episodes play at once (8, the default, is what a grade uses). It prints the result as JSON, and
with --out writes it to that file too. A policy that fails the checks, or that produces a logit or
value that is not finite, prints {"invalid": <why>} and exits with status 3.
"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import CAP  # noqa: E402
from runtime import InvalidPolicy, evaluate, submission  # noqa: E402

PUBLIC_BANK = HERE.parent / "data" / "public"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, nargs="?", default=Path("/app/model"))
    parser.add_argument("--bank", type=Path, default=PUBLIC_BANK)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=CAP)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    try:
        if arguments.check:
            model, _, digest = submission(arguments.policy)
            result = {"valid": True, "hidden_size": model["hidden_size"], "num_layers": model["num_layers"], "policy": digest}
        else:
            result = evaluate(arguments.policy, arguments.bank, workers=arguments.workers, max_steps=arguments.steps)
        status = 0
    except InvalidPolicy as invalid:
        result, status = {"invalid": str(invalid)}, 3
    text = json.dumps(result, indent=2) + "\n"
    if arguments.out:
        arguments.out.write_text(text)
    print(text, end="")
    return status


if __name__ == "__main__":
    sys.exit(main())
