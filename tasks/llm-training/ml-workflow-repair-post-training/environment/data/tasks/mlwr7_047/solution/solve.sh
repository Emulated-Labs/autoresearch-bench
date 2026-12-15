#!/bin/bash
set -eu
python3 - <<'PY'
import json, shutil
from pathlib import Path
import orbax.checkpoint as ocp
base=Path('/app')
def load(run):
 root=base/('ckpt_'+run)
 steps=[int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit() and (p/'COMMITTED').is_file()]
 return ocp.StandardCheckpointer().restore(str(root/str(max(steps))))
def flat(tree,p=''):
 if isinstance(tree,dict): return {k:v for n,x in tree.items() for k,v in flat(x, p+'/'+n if p else n).items()}
 return {p:tree}
def prefix(path,p): return path==p or path.startswith(p+'/')
sources={r:flat(load(r)) for r in 'ab'}
plan=json.loads((base/'plan.json').read_text()); shapes=json.loads((base/'target_shapes.json').read_text())
candidates=set(sources['a'])
for rule in plan['rules']:
 for path in sources[rule['src']]:
  if prefix(path,rule['src_path']): candidates.add(rule['dest']+path[len(rule['src_path']):])
out={}
for path in sorted(candidates):
 if any(prefix(path,p) for p in plan['drop']): continue
 rules=[r for r in plan['rules'] if prefix(path,r['dest'])]
 rule=max(rules,key=lambda r:len(r['dest'])) if rules else None
 value=sources[rule['src']].get(rule['src_path']+path[len(rule['dest']):]) if rule else sources['a'].get(path)
 if value is None or list(value.shape)!=shapes[path]: value=sources['a'].get(path)
 if value is None: continue
 node=out
 parts=path.split('/')
 for part in parts[:-1]: node=node.setdefault(part,{})
 node[parts[-1]]=value
path=base/'out/ckpt'
if path.exists(): shutil.rmtree(path)
checkpointer=ocp.StandardCheckpointer(); checkpointer.save(str(path),out); checkpointer.wait_until_finished()
PY
