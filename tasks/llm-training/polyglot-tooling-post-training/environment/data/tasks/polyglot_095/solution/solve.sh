#!/bin/bash
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp -R /app/northstar "$scratch/repo"
chmod -R u+w "$scratch/repo"
cd "$scratch/repo"
go work edit -dropuse ./testdata/integration/protocol
rm -rf vendor
go work vendor
go mod graph | LC_ALL=C sort > "$scratch/graph"
go work edit -json > "$scratch/work.json"
python3 - "$scratch" <<'PY'
import hashlib,json,os,sys
p=sys.argv[1]
w=json.load(open(p+'/work.json'))
members=sorted(x['DiskPath'].removeprefix('./') for x in w['Use'])
graph=open(p+'/graph').read().splitlines()
vendor={}
for root,dirs,files in os.walk('vendor'):
    for name in files:
        path=os.path.join(root,name)
        with open(path,'rb') as f: vendor[path]=hashlib.sha256(f.read()).hexdigest()
with open('/app/answer.json','w') as f: json.dump({'members':members,'graph':graph,'vendor':vendor},f,sort_keys=True)
PY
