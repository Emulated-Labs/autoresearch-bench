#!/usr/bin/env bash
# The reference solution through the real submission path: apply solution.patch (our reference
# Triton training path) to /app/cherimoya, commit, measure it here and submit. With
# AR_SOLVE=original it submits the package as it started instead, which is invalid (its block
# launches no Triton kernel).
#
# The patch's paths start with a/workspace/, so two components are stripped. Its documentation
# hunks (*.md, *.rst) are left out: their context does not match the package's documentation here,
# and a grade reads only cherimoya/cheri.py.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /app/cherimoya

if [ "${AR_SOLVE:-reference}" = original ]; then
    name=original
    notes="the package as it started, plain PyTorch"
else
    git apply -p2 --whitespace=nowarn --exclude="*.md" --exclude="*.rst" "$here/solution.patch"
    git add -A
    git commit -qm "the reference Triton training path"
    name=reference
    notes="the reference solution: conv and norm fused in Triton, forward and backward"
fi

if command -v nvidia-smi > /dev/null 2>&1; then
    /opt/venv/bin/python /app/benchmark/measure.py || echo "measure.py could not measure here"
fi
submit --name "$name" --notes "$notes"
submit --list
