#!/bin/bash
set -euo pipefail
cd /app/project
python3 - <<'PY'
import hashlib,json,pathlib,subprocess
root=pathlib.Path('/app/project')
archive=subprocess.check_output(['cargo','package','-p','shoal-parse','--list','--allow-dirty'],text=True).splitlines()
producers=[]
def visit(p):
    producers.append(p.relative_to(root).as_posix())
    for line in p.read_text().splitlines():
        if line.startswith('@ '): visit(p.parent / line[2:])
visit(root/'corpus/index.txt')
inputs={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in producers}
output=subprocess.check_output(['cargo','run','-q','-p','shoal-parse'],text=True).splitlines()
pathlib.Path('/app/answer.json').write_text(json.dumps(dict(archive=sorted(archive),inputs=inputs,producers=producers,output=output))+'\n')
PY
