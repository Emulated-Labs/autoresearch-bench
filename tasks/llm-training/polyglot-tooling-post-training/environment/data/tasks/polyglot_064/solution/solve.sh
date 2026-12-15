#!/bin/sh
set -eu
cd /app/repo
mv pnpm-lock.yaml pnpm-lock.broken
CI=true pnpm install --offline --lockfile-only --store-dir /app/store
CI=true pnpm install --offline --frozen-lockfile --store-dir /app/store
pnpm test
python3 - <<'PY'
import json, yaml, posixpath
lock=yaml.safe_load(open('/app/repo/pnpm-lock.yaml'))

def case(root):
    found={}; seen=set(); imports=set()
    def importer(path):
        if path in imports: return
        imports.add(path)
        for group in ('dependencies','optionalDependencies'):
            for name, record in lock['importers'][path].get(group,{}).items():
                ver=record['version']
                if ver.startswith('link:'): importer(posixpath.normpath(posixpath.join(path,ver[5:])))
                else: package(name,ver)
    def package(name,ver):
        key=name+'@'+str(ver)
        if key in seen: return
        seen.add(key)
        base=key.split('(')[0]
        data=lock['packages'][base]
        version=base[len(name)+1:]
        found[(name,version)]={'name':name,'version':version,'source':'npm','integrity':data['resolution']['integrity']}
        for group in ('dependencies','optionalDependencies'):
            for child,v in lock['snapshots'].get(key,{}).get(group,{}).items(): package(child,v)
    importer(root)
    return [found[k] for k in sorted(found)]
answer={'cases':[{'case':'cli','packages':case('apps/cli')},{'case':'report','packages':case('apps/report')}]}
open('/app/answer.json','w').write(json.dumps(answer,separators=(',',':'))+'\n')
PY
