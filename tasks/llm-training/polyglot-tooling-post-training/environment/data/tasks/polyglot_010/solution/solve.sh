#!/bin/sh
set -eu
python3 - <<'PY'
import json
root='/app/sdk'
read=lambda p: json.load(open(p))
paths=read(root+'/package.json')['workspaces']
items={}
for path in paths:
    p=read(root+'/'+path+'/package.json')
    items[p['name']]=(path,p)
names=sorted(items)
edges=[]
for name in names:
    for dep,old in items[name][1].get('dependencies',{}).items():
        if dep in items: edges.append((name,dep,old))
rank={'none':0,'patch':1,'minor':2,'major':3}
bumps={n:'none' for n in names}
for c in read('/app/changes.json'):
    if rank[c['bump']]>rank[bumps[c['package']]]: bumps[c['package']]=c['bump']
def version(n):
    a,b,c=map(int,items[n][1]['version'].split('.'))
    return { 'none':f'{a}.{b}.{c}', 'patch':f'{a}.{b}.{c+1}', 'minor':f'{a}.{b+1}.0', 'major':f'{a+1}.0.0' }[bumps[n]]
while True:
    dirty=False
    for owner,dep,old in edges:
        if old!=version(dep) and bumps[owner]=='none':
            bumps[owner]='patch'; dirty=True
    if not dirty: break
order=[]
while len(order)<len(names):
    possible=[n for n in names if n not in order and all(d in order for o,d,_ in edges if o==n)]
    if not possible: raise ValueError('cycle')
    order.append(possible[0])
out={'packages':[{'name':n,'version':version(n),'bump':bumps[n]} for n in names],
     'ownership':[{'name':n,'path':items[n][0]} for n in names],
     'public_edges':[{'from':o,'to':d,'range':version(d)} for o,d,_ in sorted(edges)],'build_order':order}
with open('/app/answer.json','w') as f: json.dump(out,f,indent=2); f.write('\n')
PY
