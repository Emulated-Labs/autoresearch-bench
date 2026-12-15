#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 - <<'PY'
import os, shutil
for n in ('reward.txt','reward.json','report.json'):
 p='/logs/verifier/'+n
 try:
  if os.path.isdir(p) and not os.path.islink(p): shutil.rmtree(p)
  else: os.unlink(p)
 except FileNotFoundError: pass
open('/logs/verifier/reward.txt','w').write('0\n')
open('/logs/verifier/report.json','w').write('{"failed_check":"submission"}\n')
PY
python3 /tests/check.py
