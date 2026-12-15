#!/bin/sh
set -eu
python3 - <<'PY'
import glob,json,heapq
root='/app/salt/'
files=glob.glob(root+'packages/*/package.json')+glob.glob(root+'tooling/*/package.json')+[root+'docs/package.json',root+'site/package.json']
data=[json.load(open(f)) for f in files]
names=sorted(x['name'] for x in data); name_set=set(names)
manifest=json.load(open(root+'contract.json'))['producers']
ownership=sorted([[p['output'],p['task']] for p in manifest])
edges={(dep+':build',x['name']+':build') for x in data for dep in x.get('dependencies',{}) if dep in name_set}
edges.update((p['task'],c) for p in manifest for c in p['consumers'])
nodes={n+':build' for n in names}|{p['task'] for p in manifest}
indegree={n:0 for n in nodes}; out={n:[] for n in nodes}
for a,b in edges: out[a].append(b); indegree[b]+=1
ready=[n for n in nodes if not indegree[n]]; heapq.heapify(ready); order=[]
while ready:
 n=heapq.heappop(ready); order.append(n)
 for m in out[n]:
  indegree[m]-=1
  if not indegree[m]: heapq.heappush(ready,m)
assert len(order)==len(nodes)
with open('/app/answer.json','w') as f: json.dump(dict(packages=names,ownership=ownership,public_edges=sorted(map(list,edges)),build_order=order),f)
PY
