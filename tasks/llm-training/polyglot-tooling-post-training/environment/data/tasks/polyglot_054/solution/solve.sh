#!/bin/sh
set -eu
python3 - <<'PY'
import pathlib,re,json
root=pathlib.Path('/app/repo'); old='github.com/cinder-mesh'; new='github.com/aurora-mesh'
canon=lambda s:s.replace(old,new)
packages=[]; owners={}; edges=set(); modules={}
for mod in sorted(root.glob('*/go.mod')):
    module=canon(re.search(r'^module\s+(\S+)',mod.read_text(),re.M).group(1)); modules[mod.parent]=module
for directory,module in modules.items():
    for path in sorted(directory.rglob('*.go')):
        if path.name.endswith('_test.go'): continue
        relative=path.parent.relative_to(directory).as_posix()
        package=module+('' if relative=='.' else '/'+relative)
        if package not in owners: packages.append(package); owners[package]=module
        for target in re.findall(r'"(github\.com/(?:aurora|cinder)-mesh/[^"\s]+)"',path.read_text()): edges.add((package,canon(target)))
packages.sort(); edges=sorted(edges)
deps={module:set() for module in modules.values()}
for source,target in edges:
    if target in owners and owners[source]!=owners[target]: deps[owners[source]].add(owners[target])
order=[]
while deps:
    candidate=min(m for m in deps if not deps[m]); order.append(candidate); del deps[candidate]
    for ds in deps.values(): ds.discard(candidate)
pathlib.Path('/app/answer.json').write_text(json.dumps({'packages':packages,'ownership':owners,'public_edges':edges,'build_order':order})+'\n')
PY
