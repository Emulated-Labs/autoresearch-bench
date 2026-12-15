#!/bin/sh
set -eu
cd /app/repo
npm run release >/dev/null
python3 - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('stage'); packages={}; entries=[]
for d in sorted(root.iterdir()):
 m=json.loads((d/'package.json').read_text()); packages[m['name']]=hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
 bins=set(m.get('bin',{}).values())
 for p in sorted(d.rglob('*')):
  if not p.is_file(): continue
  rel=p.relative_to(d).as_posix(); data=p.read_bytes(); mode='0644'
  if rel in bins:
   data=b'#!/usr/bin/env node\n'+data.split(b'\n',1)[1]; mode='0755'
  entries.append(dict(path=d.name+'/'+rel,type='file',mode=mode,target=None,exports=None,sha256=hashlib.sha256(data).hexdigest()))
entries.sort(key=lambda x:x['path'])
pathlib.Path('/app/answer.json').write_text(json.dumps({'packages':packages,'entries':entries},separators=(',',':'))+'\n')
PY
