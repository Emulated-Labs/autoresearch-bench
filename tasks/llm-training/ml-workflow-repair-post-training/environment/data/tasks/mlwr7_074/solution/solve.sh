#!/bin/bash
set -eu
/usr/bin/python3 - <<'PY'
import sys,json,csv,glob,os,math
sys.path.insert(0,'/opt')
import torch
from scheduler.cosine_lr import CosineLRScheduler
with open('/app/sched_args.json') as f: a=json.load(f)
base=a.pop('base_lr')
p=torch.nn.Parameter(torch.tensor(0.0)); opt=torch.optim.SGD([p],lr=base)
s=CosineLRScheduler(opt,**a); values=[]
for e in range(30):
    s.step(e); values.append(opt.param_groups[0]['lr'])
bad={}
for path in sorted(glob.glob('/app/runs/*/summary.csv')):
    with open(path) as f: rows=list(csv.DictReader(f))
    bad[os.path.basename(os.path.dirname(path))]=next((int(r['epoch']) for r in rows if not math.isclose(float(r['lr']),values[int(r['epoch'])],rel_tol=1e-9,abs_tol=0)),None)
with open('/app/out/noise_audit.json','w') as f: json.dump({'expected':[format(x,'.10e') for x in values], 'first_bad_epoch':bad},f)
PY
