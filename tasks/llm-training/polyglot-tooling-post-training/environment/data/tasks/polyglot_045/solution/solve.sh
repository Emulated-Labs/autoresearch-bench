#!/bin/sh
set -eu
python3 - <<'PY'
import base64, hashlib, json, pathlib, re, zipfile
root=pathlib.Path('/app/proxy')
def snapshot(name,version):
 path=root/name/'@v'/(version+'.zip')
 with zipfile.ZipFile(path) as z:
  files=sorted(z.namelist())
  h=hashlib.sha256()
  for f in files:
   h.update((hashlib.sha256(z.read(f)).hexdigest()+'  '+f+'\n').encode())
  integrity='h1:'+base64.b64encode(h.digest()).decode()
  mod=z.read(name+'@'+version+'/go.mod').decode()
 return path,integrity,mod

def requirements(mod):
 return re.findall(r'^require\s+(\S+)\s+(v\S+)',mod,re.M)

def version(v): return tuple(map(int,v[1:].split('.')))
targets=[]
for consumer in sorted(pathlib.Path('/app/consumers').iterdir()):
 queue=requirements((consumer/'go.mod').read_text()); seen=set(); chosen={}
 while queue:
  name,ver=queue.pop()
  if (name,ver) in seen: continue
  seen.add((name,ver))
  if name not in chosen or version(ver)>version(chosen[name]): chosen[name]=ver
  _,_,mod=snapshot(name,ver); queue.extend(requirements(mod))
 closure=[]
 for name,ver in sorted(chosen.items()):
  path,integrity,_=snapshot(name,ver)
  closure.append(dict(name=name,version=ver,source=str(path.relative_to(root)),integrity=integrity))
 targets.append(dict(target=consumer.name,closure=closure))
canonical=json.dumps(targets,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
answer={'targets':targets,'lock_digest':'sha256:'+hashlib.sha256(canonical).hexdigest()}
pathlib.Path('/app/answer.json').write_text(json.dumps(answer,ensure_ascii=False)+'\n')
PY
