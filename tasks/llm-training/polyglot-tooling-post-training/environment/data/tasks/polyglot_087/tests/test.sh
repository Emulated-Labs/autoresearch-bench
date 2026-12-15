#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"failure_class":"submission","failed_check":"answer"}\n' > /logs/verifier/report.json
timeout 60 python3 /tests/checker.py || true
