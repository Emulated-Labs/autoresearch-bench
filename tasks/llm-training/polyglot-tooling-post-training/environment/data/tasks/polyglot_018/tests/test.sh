#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 - <<'PY'
import os,shutil
for n in ('reward.txt','reward.json','report.json'):
 p='/logs/verifier/'+n
 if os.path.isdir(p) and not os.path.islink(p): shutil.rmtree(p)
 elif os.path.lexists(p): os.unlink(p)
open('/logs/verifier/reward.txt','w').write('0\n')
open('/logs/verifier/reward.json','w').write('{"reward":0}\n')
open('/logs/verifier/report.json','w').write('{"status":"rejected"}\n')
PY
timeout 30 python3 /tests/checker.py || true
