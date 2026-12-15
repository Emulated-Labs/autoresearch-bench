#!/bin/sh
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.json /logs/verifier/reward.txt /logs/verifier/report.json
printf '0\n' > /logs/verifier/reward.txt
printf '%s\n' '{"valid":false,"failure_class":"invalid_submission","reason":"answer is missing or invalid"}' > /logs/verifier/report.json
timeout 20 python3 /tests/check.py
