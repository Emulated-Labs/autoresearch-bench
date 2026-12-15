#!/bin/sh
set -eu
python3 - <<'PY'
import json,hashlib,pathlib,urllib.parse
p=pathlib.Path('/app'); lock=json.loads((p/'schemas.lock.json').read_text())
index={}
for directory in ('vendor','cache'):
 for f in (p/directory).iterdir():
  b=f.read_bytes(); index[hashlib.sha256(b).hexdigest()]=b

def refs(x):
 if isinstance(x,dict):
  for k,v in x.items():
   if k=='$ref' and isinstance(v,str) and not v.startswith('#'): yield v
   yield from refs(v)
 elif isinstance(x,list):
  for v in x: yield from refs(v)

targets=[]
for f in sorted((p/'roots').glob('*.json')):
 seen=set(); todo=list(refs(json.loads(f.read_bytes())))
 while todo:
  url=urllib.parse.urldefrag(todo.pop())[0]
  if url in seen: continue
  seen.add(url)
  doc=json.loads(index[lock[url]])
  todo.extend(urllib.parse.urljoin(url,r) for r in refs(doc))
 targets.append({'name':f.name,'closure':[{'url':u,'sha256':lock[u]} for u in sorted(seen)]})
digest=hashlib.sha256(''.join(u+' '+lock[u]+'\n' for u in sorted(lock)).encode()).hexdigest()
(p/'answer.json').write_text(json.dumps({'targets':targets,'lock_digest':digest})+'\n')
PY
