#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 -c 'import os,shutil; [(shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)) for p in ("/logs/verifier/reward.json","/logs/verifier/reward.txt","/logs/verifier/report.json") if os.path.lexists(p)]'
printf '0\n' > /logs/verifier/reward.txt
printf '{"failure_class":"submission","failed_check":"invalid"}\n' > /logs/verifier/report.json
python3 /tests/checker.py
