#!/usr/bin/env bash
# There is no reference solver for this task. This submits the starting point as it is in
# /app/solver (random spins, then greedy single-spin flips, restarted for half of each call's
# time), which checks the whole path. Its scores are the starting point in README.md.
set -euo pipefail

python3 /app/benchmark/measure.py --per-size 1

submit --name start --notes "the starting solver: random restarts of greedy single-spin descent"
submit --list
