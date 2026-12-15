#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 - <<'PY'
import os,shutil
for name in ('reward.txt','reward.json','report.json'):
 p='/logs/verifier/'+name
 if os.path.islink(p) or os.path.isfile(p): os.unlink(p)
 elif os.path.isdir(p): shutil.rmtree(p)
with open('/logs/verifier/reward.json','w') as f: f.write('{"reward":0}\n')
with open('/logs/verifier/report.json','w') as f: f.write('{"valid":false,"reward":0,"result":"rejected"}\n')
PY
timeout 90 python3 /tests/checker.py || true
