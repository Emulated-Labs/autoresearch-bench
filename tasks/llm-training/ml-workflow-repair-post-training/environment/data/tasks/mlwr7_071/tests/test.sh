#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"reason":"verification did not complete"}\n' > /logs/verifier/report.json
ulimit -c 0
timeout 240 python3 /tests/checker.py || true
