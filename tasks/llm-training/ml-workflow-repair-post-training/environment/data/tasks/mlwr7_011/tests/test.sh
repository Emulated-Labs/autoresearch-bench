#!/bin/sh
set -eu
mkdir -p /logs/verifier
python3 - <<'PY'
import os, shutil
for name in ('reward.txt','reward.json','report.json'):
 p='/logs/verifier/'+name
 if os.path.islink(p) or os.path.isfile(p): os.unlink(p)
 elif os.path.isdir(p): shutil.rmtree(p)
open('/logs/verifier/reward.txt','w').write('0\n')
PY
timeout 40s python3 /tests/checker.py || true
