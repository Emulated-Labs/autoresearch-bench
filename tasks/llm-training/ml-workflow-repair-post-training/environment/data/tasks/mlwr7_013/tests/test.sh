#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"failure_class":"submission","failed_check":"incorrect"}\n' > /logs/verifier/report.json
python3 /tests/checker.py
