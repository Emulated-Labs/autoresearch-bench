#!/bin/sh
set -eu
cd /app/channel-mark
python3 - <<'PY'
import hashlib, json, pathlib
records={}
for p in pathlib.Path('commands').rglob('*.json'):
 d=json.loads(p.read_text())
 if d['enabled']:
  records[d['name']]=(d,p.as_posix())
remaining=set(records); order=[]
while remaining:
 ready=sorted(n for n in remaining if set(records[n][0]['requires']).isdisjoint(remaining))
 if not ready: raise ValueError('cycle')
 n=ready[0]; remaining.remove(n); order.append(n)
def closure(n):
 seen=set(); stack=[n]
 while stack:
  cur=stack.pop()
  if cur not in seen:
   seen.add(cur); stack.extend(records[cur][0]['requires'])
 return sorted(records[x][1] for x in seen)
result={'commands':[dict(id=i, name=n, owner=records[n][0]['owner'],summary=records[n][0]['summary'],digest=hashlib.sha256(b''.join(pathlib.Path(p).read_bytes() for p in closure(n))).hexdigest()) for i,n in enumerate(order)],'inputs':{n:closure(n) for n in order}}
pathlib.Path('/app/answer.json').write_text(json.dumps(result,indent=2)+'\n')
PY
