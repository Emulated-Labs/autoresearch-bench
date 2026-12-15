#!/bin/sh
set -u
mkdir -p /logs/verifier
for name in reward.json reward.txt report.json; do rm -rf "/logs/verifier/$name"; done
printf '0' > /logs/verifier/reward.txt
printf '{"reward":0}' > /logs/verifier/reward.json
printf '{"reward":0}' > /logs/verifier/report.json
cp /tests/inspect_checkpoint.py /tmp/inspect_checkpoint.py
chmod 755 /tmp/inspect_checkpoint.py
chmod 700 /tests
exec timeout 150 python3 /tests/check.py
