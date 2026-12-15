#!/bin/bash
set -eu
cd /app/repo
python3 - <<'PY'
import hashlib,json,subprocess,pathlib
repo=pathlib.Path('/app/repo'); store=pathlib.Path('/app/runs')
paths=subprocess.check_output(['git','ls-tree','-r','--name-only','v1.3','--','src/'],cwd=repo,text=True).splitlines()
want={p:hashlib.md5(subprocess.check_output(['git','show','v1.3:'+p],cwd=repo)).hexdigest() for p in paths}
candidates=[]
for d in store.iterdir():
 if not d.is_dir() or not d.name.isdigit(): continue
 run=json.loads((d/'run.json').read_text()); sources=run['experiment']['sources']
 if run['status']!='COMPLETED': continue
 actual={}
 for path,stored in sources:
  actual['src/'+path]=hashlib.md5((store/stored).read_bytes()).hexdigest()
 if actual!=want: continue
 metric=json.loads((d/'metrics.json').read_text())['val_acc']['values'][-1]
 candidates.append((-metric,run['start_time'],d.name))
pathlib.Path('/app/answer.txt').write_text(min(candidates)[2]+'\n')
PY
