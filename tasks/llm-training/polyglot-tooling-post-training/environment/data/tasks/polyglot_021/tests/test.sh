#!/bin/sh
set -u
mkdir -p /logs/verifier
for f in reward.json reward.txt report.json; do rm -rf "/logs/verifier/$f"; done
printf '0\n' > /logs/verifier/reward.txt
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"status":"rejected"}\n' > /logs/verifier/report.json
exec python3 /tests/checker.py
