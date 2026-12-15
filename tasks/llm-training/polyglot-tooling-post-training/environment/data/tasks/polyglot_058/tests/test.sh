#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '{"reward":0}\n' > /logs/verifier/reward.json
exec python3 /tests/checker.py
