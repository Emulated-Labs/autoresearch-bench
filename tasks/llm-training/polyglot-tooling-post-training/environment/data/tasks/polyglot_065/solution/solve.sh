#!/bin/sh
set -eu
python3 - <<'PY'
import json, pathlib, tomllib
root = pathlib.Path('/app/repo')
base = tomllib.loads((root/'Cargo.toml').read_text())['workspace']['package']
packages, ownership, deps = [], {}, {}
fields = ['version','edition','rust-version','license','repository','homepage','readme','description','lints']
for path in sorted((root/'crates').glob('*/Cargo.toml')):
    manifest = tomllib.loads(path.read_text()); pkg = manifest['package']; name = pkg['name']
    old = name == 'diag-runtime'
    packages.append({'name':name,'edition':'2018' if old else base['edition'],'rust_version':'1.64' if old else base['rust-version'],'publish':pkg.get('publish', True)})
    ownership[name] = {f: ('none' if f == 'lints' else ('local' if f in ('edition','rust-version','description') else 'workspace')) if old else ('local' if f == 'description' else 'workspace') for f in fields}
    deps[name] = list(manifest.get('dependencies', {}))
packages.sort(key=lambda p:p['name'])
public = {p['name'] for p in packages if p['publish']}
edges = sorted([n,d] for n in public for d in deps[n] if d in public)
left = set(public); order = []
while left:
    name = min(n for n in left if all(d not in left for a,d in edges if a == n))
    order.append(name); left.remove(name)
with open('/app/answer.json','w') as f:
    json.dump({'packages':packages,'ownership':ownership,'public_edges':edges,'build_order':order},f,sort_keys=True)
PY
