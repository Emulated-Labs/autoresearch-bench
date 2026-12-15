#!/bin/sh
set -eu
cd /app/suite
python3 - <<'PY'
import json
p='release/components.json'
c=json.load(open(p))
for item in c['components']:
 if item['name']=='admin': item['path']='bin/dbctl'
open(p,'w').write(json.dumps(c,separators=(',',':'))+'\n')
PY
sh release/build.sh
python3 installer/install.py dist/maint-suite.tar dist/manifest.json /tmp/maint-installed
/tmp/maint-installed/db-backup /tmp/snapshot.json
/tmp/maint-installed/dbctl inspect /tmp/snapshot.json
/tmp/maint-installed/db-restore /tmp/snapshot.json
python3 - <<'PY'
import hashlib,json,tarfile
from pathlib import Path
manifest=Path('dist/manifest.json')
m=json.loads(manifest.read_text())
entries=[]
with tarfile.open('dist/maint-suite.tar') as t:
 for c in sorted(m['components'],key=lambda x:x['path']):
  f=t.getmember(c['path']); b=t.extractfile(f).read()
  assert hashlib.sha256(b).hexdigest()==c['sha256']
  entries.append(dict(path=f.name,type='file',mode=format(f.mode,'04o'),target=None,exports=[Path(f.name).name],sha256=hashlib.sha256(b).hexdigest()))
Path('/app/answer.json').write_text(json.dumps(dict(entries=entries,metadata_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),separators=(',',':'))+'\n')
PY
