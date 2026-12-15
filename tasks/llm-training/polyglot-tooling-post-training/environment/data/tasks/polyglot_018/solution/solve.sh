#!/bin/bash
set -eu
cd /app/repo
work=$(mktemp -d)
cp -a packages "$work/"
cp jest.config.cjs package.json "$work/"
ln -s /app/repo/node_modules "$work/node_modules"
cd "$work"
NODE_OPTIONS=--experimental-vm-modules ./node_modules/.bin/jest --runInBand --json --outputFile "$work/legacy.json" >&2
python3 - "$work" <<'PY'
import pathlib,sys
root=pathlib.Path(sys.argv[1])
for p in root.glob('packages/**/*.test.js'):
 s=p.read_text().replace("from '@jest/globals'", "from 'vitest'").replace('@jest-environment jsdom','@vitest-environment jsdom')
 if '/cli/' in str(p):
  s=s.replace("const { test, expect } = require('@jest/globals');\nconst cli = require('./index.cjs');", "import { test, expect } from 'vitest';\nimport cli from './index.cjs';")
  p.rename(p.with_suffix('.mjs'))
  p=p.with_suffix('.mjs')
 p.write_text(s)
(root/'vitest.config.mjs').write_text("import { defineConfig } from 'vitest/config'; export default defineConfig({test:{include:['packages/**/*.test.{js,mjs}'],pool:'forks',poolOptions:{forks:{singleFork:true}}}});\n")
PY
./node_modules/.bin/vitest run --reporter=json --outputFile "$work/migrated.json" >&2
python3 - "$work" <<'PY'
import json,sys,pathlib
w=pathlib.Path(sys.argv[1])
def rows(p):
 d=json.loads(p.read_text()); out={}
 for f in d['testResults']:
  scope=pathlib.Path(f['name']).parts[-3]
  for a in f['assertionResults']:
   out[(scope,a['title'])]=a['status']
 return out
l=rows(w/'legacy.json'); m=rows(w/'migrated.json')
assert l.keys()==m.keys()
res=[{'scope':s,'case':c,'legacy':l[s,c],'migrated':m[s,c],'environment':'jsdom' if s=='browser' else 'node','verdict':'compatible' if l[s,c]=='passed' and m[s,c]=='passed' else 'incompatible'} for s,c in sorted(l)]
pathlib.Path('/app/answer.json').write_text(json.dumps(res,indent=2)+'\n')
PY
