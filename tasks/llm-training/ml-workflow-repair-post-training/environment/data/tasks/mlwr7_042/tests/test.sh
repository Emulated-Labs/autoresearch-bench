#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"failure_class":"submission","reason":"not checked"}\n' > /logs/verifier/report.json
timeout 60 python3 /tests/checker.py || true
