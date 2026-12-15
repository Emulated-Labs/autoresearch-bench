#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"reward": 0}\n' > /logs/verifier/reward.json
printf '{"status": "rejected"}\n' > /logs/verifier/report.json
timeout 40 python3 /tests/checker.py || true
