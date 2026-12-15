#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"result":"rejected"}\n' > /logs/verifier/report.json
OPENBLAS_NUM_THREADS=1 timeout 60 python3 /tests/checker.py || true
