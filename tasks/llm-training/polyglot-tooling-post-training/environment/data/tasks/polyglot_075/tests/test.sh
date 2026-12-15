#!/bin/sh
set -eu
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '{"failure_class":"submission","reason":"invalid answer"}\n' > /logs/verifier/report.json
python3 /tests/checker.py
