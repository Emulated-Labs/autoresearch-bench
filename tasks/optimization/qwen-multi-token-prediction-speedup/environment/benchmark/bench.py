#!/usr/bin/env python3
"""Measure the decoder in /app/mtpspec on the dev prompts with a grade's formula
(tokens per second x memory factor, geomean over prompts), and log the attempt.

  python3 /app/benchmark/bench.py --label <idea> [--tokens 512] [--prompts N]

Prints one greppable line `dev_score: <float>` (0 if any prompt is not exact) and
appends the full record to /app/bench_history.jsonl. The dev prompts are a
proxy: a grade uses different fixed prompts of the same genres.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_run import DEV_PROMPTS, log_history, run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=None)
    ap.add_argument("--prompt-file", default=str(DEV_PROMPTS))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    s = run(a.tokens, Path(a.prompt_file), a.label, check_only=False, limit=a.prompts, quiet=a.json)
    log_history(s)
    if a.json:
        print(json.dumps(s))
    else:
        print(f"median {s['median_tokens_per_s']} tok/s  all_exact={s['all_exact']}  peak={s['peak_bytes']}")
    print(f"dev_score: {s['dev_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
