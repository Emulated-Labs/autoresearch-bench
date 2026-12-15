#!/bin/sh
set -eu
mkdir -p /logs/verifier
for f in reward.txt reward.json report.json; do rm -rf "/logs/verifier/$f"; done
printf 0 > /logs/verifier/reward.txt
timeout 45 python3 /tests/checker.py
