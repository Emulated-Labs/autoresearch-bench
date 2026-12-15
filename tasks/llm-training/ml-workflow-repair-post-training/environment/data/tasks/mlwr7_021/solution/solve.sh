#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json,glob,os
with open('/app/fixtures/checkpoint.json') as f: ck=json.load(f)
result={}
for path in sorted(glob.glob('/app/fixtures/variants/*.json')):
 with open(path) as f: model=json.load(f)
 loaded={}; mismatch=[]; used=set(); ambiguous=False
 for key in sorted(model):
  candidates=[c for c in ck if key==c or key.endswith('.'+c)]
  if not candidates: continue
  c=max(candidates,key=len)
  if model[key]!=ck[c]: mismatch.append(key); continue
  if c in used: ambiguous=True; break
  used.add(c); loaded[key]=c
 if ambiguous: r={'status':'ambiguous'}
 else: r={'status':'ok','loaded':loaded,'shape_mismatch':sorted(mismatch),'model_unloaded':sorted(set(model)-set(loaded)),'ckpt_unused':sorted(set(ck)-used)}
 result[os.path.basename(path)[:-5]]=r
with open('/app/out/alignment.json','w') as f: json.dump(result,f,sort_keys=True,indent=2); f.write('\n')
PY
