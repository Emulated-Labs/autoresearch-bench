#!/bin/sh
set -eu
python3 - <<'PY'
import json,tarfile,hashlib,base64,subprocess,tempfile,os
from pathlib import Path
base=Path('/app/workspace/packages')
sdk=json.loads((base/'sdk/package.json').read_text()); cli=json.loads((base/'cli/package.json').read_text())
rows=[]
for tag,system,cpu,libc in [('linux-x64-gnu','linux','x64','glibc'),('linux-x64-musl','linux','x64','musl'),('darwin-arm64','darwin','arm64',None),('win32-x64','win32','x64',None)]:
 for name,ref in sdk['optionalDependencies'].items():
  path=(base/'sdk'/ref.removeprefix('file:')).resolve(); raw=path.read_bytes()
  with tarfile.open(path) as t:
   m=json.load(t.extractfile('package/package.json'))
   if system not in m['os'] or cpu not in m['cpu'] or (libc and libc not in m.get('libc',[])):continue
   assert name==m['name']
   exe=m['bin']['ledger-helper']; member=t.getmember('package/'+exe); data=t.extractfile(member).read()
   with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'helper'; f.write_bytes(data); f.chmod(0o755); out=subprocess.check_output([str(f)],text=True).rstrip('\n')
   rows.append(dict(platform=tag,package=name+'@'+m['version'],integrity='sha512-'+base64.b64encode(hashlib.sha512(raw).digest()).decode(),executable=exe,mode=format(member.mode,'04o'),sha256=hashlib.sha256(data).hexdigest(),version_output=out,provenance=[name+'@'+m['version'],sdk['name']+'@'+sdk['version'],cli['name']+'@'+cli['version']]))
   break
 else:raise ValueError(tag)
Path('/app/answer.json').write_text(json.dumps(rows,indent=2)+'\n')
PY
