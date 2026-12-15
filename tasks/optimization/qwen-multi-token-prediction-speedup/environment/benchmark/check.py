#!/usr/bin/env python3
"""Exactness check of the decoder in /app/mtpspec on the dev prompts (free, unlimited).

  python3 /app/benchmark/check.py [--tokens 512] [--prompts N]

Runs serial greedy and your speculative session on each dev prompt, both with the model
code in /app/mtpspec, and applies the token rule of your /app/mtpspec/src/mtpspec/exactness.py.
A grade applies the same token rule from its own copy (benchmark/engine/fidelity.py), against
the starting decoder rather than your code, and also checks each round's ledger.
So passing here does not prove a grade passes, and a change to your model code or to
exactness.py changes the reference here too. /app/benchmark/measure.py is the
full check.
Use the full 512-token window before submitting: drift accumulates over long windows
and short checks miss it.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_run import DEV_PROMPTS, run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=None, help="only the first N dev prompts")
    ap.add_argument("--prompt-file", default=str(DEV_PROMPTS))
    a = ap.parse_args()
    s = run(a.tokens, Path(a.prompt_file), "check", check_only=True, limit=a.prompts, quiet=False)
    bad = [p for p in s["per_prompt"] if not p["exact"]]
    if bad:
        print(f"check FAILED: {len(bad)}/{len(s['per_prompt'])} prompts not exact at {a.tokens} tokens")
        return 1
    print(f"check ok: {len(s['per_prompt'])} prompts exact at {a.tokens} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
