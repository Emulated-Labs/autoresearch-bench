#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import json,csv,os,glob
import numpy as np
from rliable import library, metrics
root='/app'
with open(root+'/manifest.json') as f: m=json.load(f)
with open(root+'/budget.json') as f: budgets=json.load(f)
with open(root+'/ref_scores.json') as f: refs=json.load(f)
matrices={}; out={}
for algo in sorted(m['algorithms']):
    scores=np.zeros((len(m['seeds']),len(m['tasks'])))
    complete=True
    for i,seed in enumerate(m['seeds']):
        for j,task in enumerate(m['tasks']):
            paths=sorted(glob.glob(f'{root}/runs/{algo}/{task}/seed{seed}/*/progress.csv'),reverse=True)
            for path in paths:
                with open(path,newline='') as f: rows=list(csv.DictReader(f))
                if rows and int(rows[-1]['total_timesteps'])>=budgets[task]:
                    x=sum(float(row['ep_rew_mean']) for row in rows[-3:])/3
                    r=refs[task]; scores[i,j]=(x-r['random'])/(r['reference']-r['random'])
                    break
            else: complete=False
    if complete: matrices[algo]=scores
    else: out[algo]='incomplete'
np.random.seed(0)
points, intervals=library.get_interval_estimates(matrices,metrics.aggregate_iqm,reps=2000)
for algo in matrices:
    out[algo]={'iqm':f'{points[algo]:.4f}','ci':[f'{float(np.asarray(v).reshape(-1)[0]):.3f}' for v in intervals[algo]]}
os.makedirs(root+'/out',exist_ok=True)
with open(root+'/out/iqm.json','w') as f: json.dump(out,f,sort_keys=True)
PY
