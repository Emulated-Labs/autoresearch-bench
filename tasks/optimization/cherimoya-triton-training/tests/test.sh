#!/usr/bin/env bash
# Grade the cherimoya package in /app/cherimoya. grade.py writes reward.json, report.txt and
# report.json in LOG_DIR. A fault of the grader itself leaves no reward.json, so the grade is
# recorded as failed.
set -euo pipefail
exec python3 "$(cd "$(dirname "$0")" && pwd)/grade.py" "$@"
