#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '%s\n' '{"failure_class":"submission","failed_check":"answer"}' > /logs/verifier/report.json
timeout 20 python3 /tests/checker.py || true
