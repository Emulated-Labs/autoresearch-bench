#!/usr/bin/env bash
# Grade /app/model. grade.py writes reward.json, report.txt and report.json in LOG_DIR. A fault of the
# grader itself leaves no reward.json, so the grade is recorded as failed. The grade runs on the image's
# system interpreter, where the judge's stack is.
set -euo pipefail
exec /usr/bin/python3 -B "$(cd "$(dirname "$0")" && pwd)/grade.py" "$@"
