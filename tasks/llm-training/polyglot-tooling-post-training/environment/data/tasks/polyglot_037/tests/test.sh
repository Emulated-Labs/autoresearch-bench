#!/bin/sh
# Writes a 0 reward first so that any later failure still leaves a score; check.py replaces it.
set -u
TESTS="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
LOG_DIR="${LOG_DIR:-/logs/verifier}"
export LOG_DIR
mkdir -p "$LOG_DIR" 2>/dev/null
rm -rf "$LOG_DIR/reward.json" "$LOG_DIR/reward.txt" "$LOG_DIR/report.json"
printf '{"reward": 0.0}\n' > "$LOG_DIR/reward.json"
timeout 120 python3 -I "$TESTS/check.py"
exit 0
