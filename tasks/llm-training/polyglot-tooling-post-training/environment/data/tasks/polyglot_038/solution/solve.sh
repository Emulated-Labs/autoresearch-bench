#!/bin/sh
set -eu
python3 - <<'PY'
import json,hashlib,glob
base='/app/workspace'; ms={}
for p in glob.glob(base+'/modules/*/module.json'):
 n=p.split('/')[-2]; ms[n]=json.load(open(p))
order=[]
while len(order)<len(ms):
 n=min(k for k,v in ms.items() if k not in order and set(v['requires'])<=set(order)); order.append(n)
inputs={}; outputs=[]
for n in order:
 m=ms[n]; paths={f'modules/{n}/{p}' for p in m['inputs']}
 for dep in m['requires']: paths.update(x['path'] for x in inputs[dep])
 records=[{'path':p,'sha256':hashlib.sha256(open(base+'/'+p,'rb').read()).hexdigest()} for p in sorted(paths)]
 inputs[n]=records
 digest=hashlib.sha256(''.join(x['path']+' '+x['sha256']+'\n' for x in records).encode()).hexdigest()
 outputs.extend({'path':f'modules/{n}/{p}','sha256':digest} for p in m['outputs'])
json.dump({'order':order,'inputs':inputs,'outputs':sorted(outputs,key=lambda x:x['path'])},open('/app/answer.json','w'))
PY
