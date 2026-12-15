#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"reward":0.0}\n' > /logs/verifier/reward.json
printf '{"reward":0.0,"failed_check":"submission","failure_class":"submission_failure"}\n' > /logs/verifier/report.json
python3 /tests/checker.py
