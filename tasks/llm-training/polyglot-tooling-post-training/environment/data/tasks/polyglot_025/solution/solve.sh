#!/bin/bash
set -eu
cd /app/repo
python3 - <<'PY'
import json
p='packages/adapter-http/package.json'
d=json.load(open(p)); d['dependencies']['@bufbuild/protobuf']='catalog:stable'; d['peerDependencies']['@bufbuild/protobuf']='^1.10.0'
open(p,'w').write(json.dumps(d,indent=2)+'\n')
PY
pnpm install --offline --store-dir /app/store >/dev/null
python3 - <<'PY'
import json, yaml
from pathlib import Path
lock=yaml.safe_load(Path('pnpm-lock.yaml').read_text())
def graph(root):
 seen=set(); pkgs={}
 def visit(path):
  if path in seen: return
  seen.add(path)
  for name, entry in lock['importers'][path].get('dependencies',{}).items():
   version=entry['version']
   if version.startswith('link:'):
    visit('packages/'+name.split('/')[-1]); continue
   version=version.split('(')[0]
   k=name+'@'+version
   pkgs[name]={'name':name,'version':version,'source':'npm','integrity':lock['packages'][k]['resolution']['integrity']}
 visit('packages/'+root)
 return [pkgs[n] for n in sorted(pkgs)]
cases=[{'case':c,'packages':graph(c)} for c in ('cli','console','migration')]
Path('/app/answer.json').write_text(json.dumps({'cases':cases},separators=(',',':'))+'\n')
PY
