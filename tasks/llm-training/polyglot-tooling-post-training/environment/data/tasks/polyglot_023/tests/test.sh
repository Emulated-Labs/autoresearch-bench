#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '{"reward": 0}\n' > /logs/verifier/reward.json
printf '{"reward": 0}\n' > /logs/verifier/report.json
timeout 40 python3 /tests/check.py
