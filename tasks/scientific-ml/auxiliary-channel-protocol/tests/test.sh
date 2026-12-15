#!/usr/bin/env bash
# Grade /app/solution/protocol.py. grade.py writes reward.json, report.txt and report.json in
# LOG_DIR. A fault of the grader itself leaves no reward.json, so the grade is recorded as failed.
set -euo pipefail
exec /opt/owlbench/bin/python "$(cd "$(dirname "$0")" && pwd)/grade.py" "$@"
