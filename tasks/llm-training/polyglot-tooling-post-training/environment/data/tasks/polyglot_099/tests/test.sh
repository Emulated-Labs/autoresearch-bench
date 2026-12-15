#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"failure_class":"submission","failed_check":"invalid"}\n' > /logs/verifier/report.json
timeout 30s python3 /tests/checker.py
exit 0
