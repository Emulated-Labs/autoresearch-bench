#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '%s\n' '{"valid":false,"failure_class":"grader_failure","reason":"verifier did not finish"}' > /logs/verifier/report.json
python3 /tests/checker.py
