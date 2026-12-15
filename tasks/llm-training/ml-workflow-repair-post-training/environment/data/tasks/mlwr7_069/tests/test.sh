#!/bin/sh
set -u
LOG_DIR="${LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
rm -rf "$LOG_DIR/reward.json" "$LOG_DIR/reward.txt" "$LOG_DIR/report.json"
printf '{"reward":0}\n' > "$LOG_DIR/reward.json"
printf '0\n' > "$LOG_DIR/reward.txt"
python3 -I /tests/verify.py
