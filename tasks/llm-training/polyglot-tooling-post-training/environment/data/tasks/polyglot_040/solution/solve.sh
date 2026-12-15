#!/bin/sh
set -eu
cd /app/repo
sed -i 's/toolchain go1\.23\.9/toolchain go1.23.2/' migration/go.mod
GOTOOLCHAIN=auto GOPROXY=off ./check.sh
python3 - <<'PY'
from pathlib import Path
import json,hashlib,re
root=Path('/app/repo'); mods={}
for p in root.glob('*/go.mod'):
 data=p.read_bytes(); s=data.decode(); name=re.search(r'^module (\S+)',s,re.M).group(1)
 deps=re.findall(r'^\s*(example\.org/backup/\S+) v0\.1\.0$',s,re.M)
 mods[name]=(p.parent.name,data,deps)
targets=[]
for name in sorted(mods):
 seen=set()
 def walk(n):
  if n in seen:return
  seen.add(n)
  for d in mods[n][2]:walk(d)
 walk(name)
 closure=[dict(name=n,version='v0.1.0',source=mods[n][0],integrity='sha256:'+hashlib.sha256(mods[n][1]).hexdigest()) for n in sorted(seen)]
 targets.append(dict(name=name,closure=closure))
encoded=json.dumps(targets,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
Path('/app/answer.json').write_text(json.dumps(dict(targets=targets,lock_digest='sha256:'+hashlib.sha256(encoded).hexdigest()))+'\n')
PY
