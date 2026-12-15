#!/bin/sh
set -eu
cd /app/atlas
python3 - <<'PY'
import json, pathlib, tomllib
root=pathlib.Path('.')
ws=tomllib.loads((root/'Cargo.toml').read_text())
ps={}
for p in ws['workspace']['members']:
 d=tomllib.loads((root/p/'Cargo.toml').read_text()); ps[d['package']['name']]=d
edges=sorted([n,k] for n,p in ps.items() for k in p.get('dependencies',{}) if k in ps)
def resolve(roots):
 active=set(roots); feats={n:set() for n in ps}
 while True:
  before=(frozenset(active),tuple((n,tuple(sorted(feats[n]))) for n in sorted(ps)))
  for n in list(active):
   p=ps[n]; deps=p.get('dependencies',{}); defs=p.get('features',{})
   enabled_deps={k for k,v in deps.items() if not v.get('optional',False)}
   for f in list(feats[n]):
    for v in defs.get(f,[]):
     if v.startswith('dep:'): enabled_deps.add(v[4:])
     elif '/' in v:
      dep,feature=v.split('/',1); enabled_deps.add(dep); feats[dep].add(feature)
     else: feats[n].add(v)
   for k in enabled_deps:
    active.add(k); feats[k].update(deps[k].get('features',[]))
  after=(frozenset(active),tuple((n,tuple(sorted(feats[n]))) for n in sorted(ps)))
  if after==before: break
 return active,feats
pa,pf=resolve(['geo-sdk','geo-cli','geo-service','geo-package'])
da,df=resolve(['geo-examples','geo-bench'])
names=sorted(ps)
packages=[dict(name=n,production=sorted(pf[n]) if n in pa else None,development=sorted(df[n]) if n in da else None) for n in names]
ownership=[dict(name=n,scope=('shared' if n in pa and n in da else 'production' if n in pa else 'development' if n in da else 'unused')) for n in names]
remaining=set(names); order=[]
while remaining:
 ready=[n for n in remaining if all(b not in remaining for a,b in edges if a==n)]
 if not ready: raise ValueError('cycle')
 n=min(ready); remaining.remove(n); order.append(n)
pathlib.Path('/app/answer.json').write_text(json.dumps(dict(packages=packages,ownership=ownership,public_edges=edges,build_order=order),indent=2)+'\n')
PY
