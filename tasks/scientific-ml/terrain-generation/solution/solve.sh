#!/usr/bin/env bash
# The reference solution through the real submit path: a procedural model with nothing learned
# (model/sample.py: the conditioning's block means interpolated, plus power-law noise scaled by the
# blocks' relief), measured here on a few training tiles and then submitted.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/model/sample.py" /app/model/sample.py
ls /app/data/train | head -200 > /tmp/names.txt
python3 /app/evaluator/evaluate.py --model /app/model --names /tmp/names.txt --count 500 \
    || echo "evaluate.py found a problem (the grade decides)"
submit --name procedural --notes "the reference solution: the conditioning interpolated plus power-law noise, nothing learned"
submit --list
