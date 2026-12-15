#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"reason":"checker did not finish","failure_class":"submission_failure"}\n' > /logs/verifier/report.json
timeout 90 python3 /tests/check.py
