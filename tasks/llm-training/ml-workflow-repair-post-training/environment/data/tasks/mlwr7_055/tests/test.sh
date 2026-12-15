#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"failure_class":"submission_error"}\n' > /logs/verifier/report.json
python3 /tests/check.py
