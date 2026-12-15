#!/bin/sh
set -eu
work=$(mktemp -d)
cp -a /app/project/. "$work/"
cd "$work"
node --input-type=module <<'JS'
import fs from 'node:fs';
const p=JSON.parse(fs.readFileSync('package.json'));
p.exports['.'].browser='./dist/browser.js';
p.files=['dist'];
fs.writeFileSync('package.json',JSON.stringify(p));
JS
pnpm run compile >/dev/null
pnpm run assets >/dev/null
pnpm pack --pack-destination "$work" >/dev/null
python3 - <<'PY'
import glob,hashlib,json,tarfile
p=json.load(open('package.json'))
h=lambda x:hashlib.sha256(open(x,'rb').read()).hexdigest()
inputs=['tsconfig.json','src/browser.ts','src/node.ts','src/worker.ts','scripts/assets.mjs','assets/schema.json','assets/sieve.hex']
assets=['dist/schema.json','dist/sieve.wasm']
with tarfile.open(glob.glob('*.tgz')[0]) as t:
    manifest=sorted(x.name.removeprefix('package/') for x in t if x.isfile())
result={'manifest':manifest,'exports':p['exports'],'producers':['pnpm run compile','pnpm run assets'],'inputs':{x:h(x) for x in inputs},'assets':{x:h(x) for x in assets}}
with open('/app/answer.json','w') as f: json.dump(result,f,sort_keys=True,indent=2); f.write('\n')
PY
