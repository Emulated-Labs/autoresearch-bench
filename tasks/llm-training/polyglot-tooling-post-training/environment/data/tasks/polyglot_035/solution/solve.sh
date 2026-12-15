#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import hashlib, json, os, pathlib, shutil, subprocess, tempfile
src = pathlib.Path('/app/source/openvidu-dashboard')
with tempfile.TemporaryDirectory() as td:
    root = pathlib.Path(td) / 'dashboard'
    shutil.copytree(src, root, symlinks=True)
    for p in root.rglob('*'):
        if not p.is_symlink():
            try: p.chmod(p.stat().st_mode | 0o200)
            except OSError: pass
    pkg = root / 'dashboard-ce/typings'
    for directory in ('schema', 'fixtures'):
        shutil.rmtree(pkg / directory)
    meta = pathlib.Path(td) / 'meta.json'
    tool = root / 'node_modules/.pnpm/esbuild@0.28.2/node_modules/esbuild/bin/esbuild'
    subprocess.run([str(tool), 'dashboard-ce/typings/contract/generate.ts', '--bundle', '--packages=external', '--platform=node', '--format=esm', '--metafile='+str(meta), '--outfile='+str(pathlib.Path(td)/'bundle.mjs')], cwd=root, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    paths = set(json.loads(meta.read_text())['inputs'])
    paths.update(['.prettierrc', 'package.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml', 'tsconfig.base.json', 'dashboard-ce/typings/package.json', 'dashboard-ce/typings/tsconfig.json'])
    def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    inputs = [{'path': name, 'sha256': digest(root / name)} for name in sorted(paths)]
    subprocess.run([str(pkg / 'node_modules/.bin/tsx'), 'contract/generate.ts'], cwd=pkg, check=True, stdout=subprocess.DEVNULL)
    outputs = [{'path': str(p.relative_to(root)), 'sha256': digest(p)} for d in ('schema', 'fixtures') for p in (pkg/d).iterdir() if p.is_file()]
    outputs.sort(key=lambda x: x['path'])
    import re
    graph = pathlib.Path('/app/GRAPH.md').read_text()
    first = graph.splitlines()[2]
    names = re.findall(r'`([^`]+)`', first.split('`contract` runs')[0])
    producer = re.search(r'`([^`]+)` runs', first).group(1)
    deps = {name: ({producer} if name != producer else set()) for name in names}
    order = []
    while deps:
        ready = min(name for name, needs in deps.items() if not needs)
        order.append(ready)
        del deps[ready]
        for needs in deps.values(): needs.discard(ready)
    answer = {'order':order, 'inputs':inputs, 'outputs':outputs}
    pathlib.Path('/app/answer.json').write_text(json.dumps(answer, indent=2)+'\n')
PY
