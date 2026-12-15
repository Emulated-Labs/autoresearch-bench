#!/usr/bin/env bash
set -euo pipefail
python3 /tests/grade.py --predictions /app/results/kappa.npy --out "${LOG_DIR:-/logs/verifier}"
