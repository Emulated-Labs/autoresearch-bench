#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '{"reward":0}\n' > /logs/verifier/reward.json
printf '{"failure_class":"submission","failed_check":"answer"}\n' > /logs/verifier/report.json
timeout 30 python3 -I /tests/verify.py
exit 0
