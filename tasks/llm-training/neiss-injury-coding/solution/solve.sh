#!/bin/bash
# The reference solution, as an oracle run executes it: the model is written to /app/model
# and sent through the real `submit`. With AR_SOLVE set to a shortcut's name (constant_codes,
# self_taught, templated_lookup, resaved_base, untouched_copy), that shortcut is run and submitted
# instead.
set -euo pipefail
script="solve.py"
name="oracle"
if [ -n "${AR_SOLVE:-}" ]; then
    script="shortcuts/${AR_SOLVE}.py"
    name="shortcut-${AR_SOLVE}"
fi

cd /solution
PYTHONPATH=/solution:/app python3 "/solution/$script"

submit --name "$name" --notes "the checkpoint solution/$script wrote to /app/model"
submit --list
