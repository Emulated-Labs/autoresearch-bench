#!/bin/sh
mkdir -p /logs/verifier
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/report.json
echo 0 > /logs/verifier/reward.txt
echo '{"reward":0}' > /logs/verifier/reward.json
echo '{"status":"invalid"}' > /logs/verifier/report.json
exec python3 /tests/checker.py
