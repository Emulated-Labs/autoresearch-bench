#!/bin/sh
set -eu
cd /app/workspace
python3 - <<'PY'
import json, pathlib
ps=[json.loads(p.read_text()) for p in pathlib.Path('packages').glob('*/package.json')]; b={p['name']:p for p in ps}; names=sorted(b)
edges=sorted([{'from':n,'to':d,'kind':k,'range':'^'+b[d]['version']} for n in names for k in ('dependencies','peerDependencies') for d in b[n].get(k,{}) if d in b],key=lambda e:(e['from'],e['to'],e['kind']))
todo={n:{e['to'] for e in edges if e['from']==n} for n in names}; order=[]
while todo:
 n=min(n for n in todo if not todo[n]); order.append(n); del todo[n]
 for v in todo.values(): v.discard(n)
out={'packages':[{'name':n,'version':b[n]['version']} for n in names],'ownership':{n:b[n]['x-owner'] for n in names},'public_edges':edges,'build_order':order}
pathlib.Path('/app/answer.json').write_text(json.dumps(out,indent=2)+'\n')
PY
