#!/bin/sh
set -eu
python3 - <<'PY'
import json, pathlib, re, tomllib
root=pathlib.Path('/app/ledgerline')
paths=sorted(root.glob('crates/*/Cargo.toml'))+sorted(root.glob('tools/*/Cargo.toml'))
packages={}
for p in paths:
 d=tomllib.loads(p.read_text()); name=d['package']['name']
 deps={k for k,v in d.get('dependencies',{}).items() if isinstance(v,dict) and 'path' in v}
 source=p.parent/'src/lib.rs'
 pub=set(re.findall(r'^pub use ([a-z_]+) as ',source.read_text(),re.M)) if source.exists() else set()
 packages[name]=(p.parent.relative_to(root).as_posix(),deps,pub)
names=sorted(packages)
order=[]
while len(order)<len(names):
 ready=[n for n in names if n not in order and packages[n][1].issubset(order)]
 if not ready: raise ValueError('cycle')
 order.append(ready[0])
out={'packages':[{'name':n,'path':packages[n][0]} for n in names], 'ownership':{'outer':[n for n in names if packages[n][0].startswith('crates/')], 'tool':[n for n in names if packages[n][0].startswith('tools/')]}, 'public_edges':[[n,d] for n in names for d in sorted(packages[n][2])], 'build_order':order}
pathlib.Path('/app/answer.json').write_text(json.dumps(out,indent=2)+'\n')
PY
