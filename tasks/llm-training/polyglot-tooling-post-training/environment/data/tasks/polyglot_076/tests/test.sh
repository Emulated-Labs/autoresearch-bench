#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '{"reward":0.0}\n' > /logs/verifier/reward.json
printf '{"failure_class":"submission_error"}\n' > /logs/verifier/report.json
python3 -I /tests/checker.py
exit 0
