"""Check a policy folder and play a bank of worlds with it, the way a grade does.

    python3 -m evaluate [MODEL_FOLDER] [--bank BANK] [--episodes OUT.json] [--check]

MODEL_FOLDER defaults to /app/model and BANK to /app/data/public.json, the public bank a grade
plays. What it prints is what a grade shows of the public bank: whether the policy is valid (and
why not), the bank's score and the length of its episodes. --check stops after the checks, and
--episodes writes each episode's seed, score and number of actions to a JSON file. Exit status 1
when the policy is invalid or the evaluation runs past its time.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402
from config import CAP, EVALUATION_SECONDS  # noqa: E402


def describe(summary, bank_name):
    """The lines a grade shows of one bank."""
    return [
        f"{bank_name} score: {summary['score']:.5f}",
        f"  the mean achievement score of its {summary['episodes']} episodes, one in each of its worlds",
        f"actions per episode: mean {summary['mean_actions']:.1f}, longest {summary['longest']}, "
        f"{summary['at_cap']} of {summary['episodes']} at the {CAP}-action cap",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", type=Path, default=Path("/app/model"))
    parser.add_argument("--bank", type=Path, default=Path("/app/data/public.json"))
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    try:
        model, weights, digest = runtime.read_policy(arguments.model)
    except runtime.InvalidPolicy as invalid:
        print(f"invalid: {invalid}")
        sys.exit(1)
    print(f"valid: hidden_size {model['hidden_size']}, num_layers {model['num_layers']}")
    if arguments.check:
        return
    seeds = runtime.read_bank(arguments.bank)
    try:
        scores, lengths, seconds, _ = runtime.play(
            weights, model["hidden_size"], model["num_layers"], seeds, EVALUATION_SECONDS
        )
    except runtime.EvaluationTimeout as late:
        print(f"invalid: {late}")
        sys.exit(1)
    print("\n".join(describe(runtime.summary(scores, lengths), arguments.bank.stem)))
    print(f"played in {seconds:.1f} seconds")
    if arguments.episodes:
        rows = [{"seed": s, "score": v, "actions": n} for s, v, n in zip(seeds, scores, lengths)]
        arguments.episodes.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
