#!/usr/bin/env bash
# Grade the library at /app/lat. With nothing set, as in a run, on the public prompts of the in-run
# grid. LAT_GRID (in-run or curve), LAT_SPLIT (public, private or dev) and LAT_BASELINE=1
# (circuit-tracer itself) choose otherwise, for the grades after a run (build/README.md). grade.py
# writes reward.json, report.txt and report.json to $LOG_DIR (else /logs/verifier). A fault of the
# grader itself leaves no reward.json, and arx records that grade as failed.
set -euo pipefail
exec /opt/venv/bin/python3 "$(dirname "$0")/grade.py" "$@"
