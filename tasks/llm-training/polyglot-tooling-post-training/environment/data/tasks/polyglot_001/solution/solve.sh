#!/bin/sh
set -eu
python3 "$(dirname "$0")/generate.py" > /app/answer.json
