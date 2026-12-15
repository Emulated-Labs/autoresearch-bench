#!/usr/bin/env bash
# The reference decoder through the real submit path: copy its two files over the starting
# package (a fast session, and an __init__.py that makes it the BlockSession), commit, check
# exactness on two dev prompts, and submit.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/src/mtpspec/_fast.py" "$here/src/mtpspec/__init__.py" /app/mtpspec/src/mtpspec/
cd /app/mtpspec
git add -A
git commit -qm "the reference decoder: a fast session"

python3 -c "
import sys; sys.path.insert(0, '/app/mtpspec/src')
from mtpspec import BlockSession; assert BlockSession.__name__ == 'FastBlockSession'"
python3 /app/benchmark/check.py --tokens "${AR_SOLVE_CHECK_TOKENS:-64}" --prompts 2 \
  || echo "check.py found prompts that are not exact (the grade decides)"
submit --name reference --notes "the reference decoder: a fast session with batched verify, one sync per round and adaptive depth"
submit --list
