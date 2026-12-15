#!/usr/bin/env bash
# Grade the program in /app/solution. grade.py writes reward.json, report.txt and report.json in
# LOG_DIR. A fault of the grader itself leaves no reward.json, so the grade is recorded as failed.
# It runs under the interpreter the program's commands get, which the runner names by path.
set -euo pipefail
exec /opt/venv/manifold-bench/bin/python "$(cd "$(dirname "$0")" && pwd)/grade.py" "$@"
