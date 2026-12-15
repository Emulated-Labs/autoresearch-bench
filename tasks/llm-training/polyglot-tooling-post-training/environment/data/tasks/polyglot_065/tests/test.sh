#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"failed_check":"submission","failure_class":"invalid_submission"}\n' > /logs/verifier/report.json
timeout 45 python3 /tests/checker.py
