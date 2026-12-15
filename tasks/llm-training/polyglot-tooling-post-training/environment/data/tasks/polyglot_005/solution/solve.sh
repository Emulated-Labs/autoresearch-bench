#!/bin/bash
set -eu
cd /app/repo
rm -rf packages/client/generated/client packages/client/dist
npm run generate
node - <<'JS'
const fs = require('fs');
const path = 'packages/client/tsconfig.build.json';
const config = JSON.parse(fs.readFileSync(path, 'utf8'));
config.include = ['src/**/*.ts', 'generated/client/**/*.ts'];
fs.writeFileSync(path, JSON.stringify(config, null, 2) + '\n');
JS
npm run build:client
python3 - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('.')
catalog=json.loads((root/'packages/schema/catalog.json').read_text())
inputs=['packages/generator/generate.cjs','packages/schema/catalog.json']+['packages/schema/'+x for x in catalog['imports']]
outputs=[str(x) for x in (root/'packages/client/generated/client').glob('*.ts')]
def records(paths):
 return [{'path':x,'sha256':hashlib.sha256((root/x).read_bytes()).hexdigest()} for x in sorted(paths)]
pathlib.Path('/app/answer.json').write_text(json.dumps({'order':['schema','generator','client'],'inputs':records(inputs),'outputs':records(outputs)},indent=2)+'\n')
PY
