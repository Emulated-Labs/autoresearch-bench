#!/usr/bin/env bash
# The reference protocol through the real submit path: copy it into /app/solution, check it and
# submit it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p /app/solution
cp "$here/protocol.py" /app/solution/protocol.py
/opt/owlbench/bin/python /app/evaluator/check_protocol.py /app/solution/protocol.py

submit --name reference --notes "the reference protocol: low-resolution Gaussian noise upsampled to 28 by 28, 200 epochs"
submit --list
