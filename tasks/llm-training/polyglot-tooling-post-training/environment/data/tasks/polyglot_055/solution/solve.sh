#!/bin/bash
set -eu
cd /app/lantern
python3 - <<'PY'
import json
p='packaging/release.json'
m=json.load(open(p))
for e in m['entries']:
 if e['path']=='lantern/bin/lantern-credential': e['kind']='binary'
open(p,'w').write(json.dumps(m)+'\n')
PY
python3 packaging/release.py
sh fixtures/install.sh
python3 - <<'PY'
import hashlib,json,tarfile
m=json.load(open('packaging/release.json'))
exports={e['path']:e['exports'] for e in m['entries']}
entries=[]
with tarfile.open('dist/lantern-linux-amd64.tar.gz') as t:
 for x in sorted(t.getmembers(),key=lambda x:x.name):
  entries.append(dict(path=x.name,type='directory' if x.isdir() else 'file',mode=format(x.mode,'04o'),target=None,exports=exports.get(x.name,[]),sha256=None if x.isdir() else hashlib.sha256(t.extractfile(x).read()).hexdigest()))
b=json.dumps(entries,sort_keys=True,separators=(',',':')).encode()
open('/app/answer.json','w').write(json.dumps(dict(entries=entries,metadata_sha256=hashlib.sha256(b).hexdigest()))+'\n')
PY
