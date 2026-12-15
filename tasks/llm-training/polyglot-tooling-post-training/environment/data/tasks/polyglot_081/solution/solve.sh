#!/bin/bash
set -euo pipefail
exec python3 "$(dirname "$0")/solve.py" /app/repo /app/answer.json
