#!/bin/sh
set -u
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
/usr/bin/python3 /tests/checker.py
