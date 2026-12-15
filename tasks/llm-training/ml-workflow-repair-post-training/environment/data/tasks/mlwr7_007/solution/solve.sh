#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json,pathlib,csv
root=pathlib.Path('/app/oci'); base=root/'blobs'/'sha256'
def read(d): return json.loads((base/d.split(':')[1]).read_bytes())
index=json.loads((root/'index.json').read_text()); tags={}; indices={}
def descend(desc, tag):
 d=desc['digest']; obj=read(d)
 if 'manifests' in obj:
  indices[d]=obj
  for child in obj['manifests']: descend(child,tag)
 elif 'config' in obj: tags.setdefault(d,set()).add(tag)
for desc in index['manifests']: descend(desc,desc['annotations']['org.opencontainers.image.ref.name'])
allm={}; configs={}
for p in base.iterdir():
 try: o=json.loads(p.read_bytes())
 except (ValueError,UnicodeDecodeError): continue
 if 'config' in o and 'layers' in o:
  d='sha256:'+p.name; co=read(o['config']['digest']); plat=co['os']+'/'+co['architecture']; allm[d]=plat; configs.setdefault(o['config']['digest'],set()).add(d)
bytag={d['annotations']['org.opencontainers.image.ref.name']:d['digest'] for d in index['manifests']}
def resolve(run):
 ident=bytag.get(run['image'],run['image']); selected=set()
 if ident in indices:
  selected={d['digest'] for d in indices[ident]['manifests'] if d['platform']['os']+'/'+d['platform']['architecture']==run['platform']}
 elif ident in allm:
  if run['image'] in bytag and allm[ident]!=run['platform']: selected=set()
  else: selected={ident}
 elif ident in configs: selected=configs[ident]
 if not selected: return ['-','-','unknown']
 tagged={d for d in selected if tags.get(d)}
 if tagged: selected=tagged
 names=set().union(*(tags.get(d,{'UNREFERENCED'}) for d in selected)); platforms={allm[d] for d in selected}
 status='ambiguous' if len(names)>1 else ('unreferenced' if names=={'UNREFERENCED'} else 'ok')
 return [';'.join(sorted(names)),';'.join(sorted(platforms)),status]
runs=[json.loads(x) for x in pathlib.Path('/app/runs.jsonl').read_text().splitlines()]
with open('/app/out/runs_resolved.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n'); w.writerow(['run_id','tag','platform','status'])
 for run in sorted(runs,key=lambda x:x['run_id']): w.writerow([run['run_id'],*resolve(run)])
PY
