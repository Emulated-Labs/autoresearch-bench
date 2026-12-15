#!/bin/bash
set -eu
cd /app/project
rm -rf generated cmd/watch/index.json
for f in plugins/*/spec.json; do go run ./cmd/generate manifest "$f"; done
go run ./cmd/generate index generated
python3 - <<'PY'
import glob, hashlib, json, os
h=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()
edges=[]; manifests=[]
for spec in sorted(glob.glob('plugins/*/spec.json')):
 name=spec.split('/')[1]; dest='generated/'+name+'.json'
 edges.extend([[spec,dest],['cmd/generate/main.go',dest],[dest,'cmd/watch/index.json']])
 manifests.append({'path':dest,'sha256':h(dest),'command':json.load(open(dest))['command']})
edges.extend([['cmd/generate/main.go','cmd/watch/index.json'],['cmd/watch/index.json','watch']])
answer={'edges':sorted(edges),'manifests':manifests,'index_sha256':h('cmd/watch/index.json'),'commands':sorted(m['command'] for m in manifests)}
with open('/app/answer.json','w') as f: json.dump(answer,f)
PY
