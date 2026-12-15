#!/usr/bin/env bash
# The reference decoder through the real submit path: train it into /app/solution from day A and
# day B's unlabeled calibration frames (about 6 minutes on 8 CPUs), submit it and wait for the
# grade (a real-time stream, about half an hour).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "$here/train.py" /app/data /app/solution
echo "the reference decoder is in /app/solution"

submit --name reference --notes "the reference decoder" --timeout 5400
submit --list
