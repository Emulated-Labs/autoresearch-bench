#!/bin/bash
set -eu
python3 - <<'PY'
import json, os, pathlib, shutil, subprocess, tempfile
src=pathlib.Path('/app/relay')
rows=[]
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    for state in ('legacy','migrated'):
        shutil.copytree(src,root/state)
    migrated=root/'migrated'
    for f in [migrated/'go.work', *(migrated/s/'go.mod' for s in ('gateway','admin','worker','httpkit'))]:
        f.write_text(f.read_text().replace('go 1.21','go 1.22'))
    for scope,setting in [('gateway','httpmuxgo121=1'),('worker','tlsrsakex=1')]:
        f=migrated/scope/'main.go'
        f.write_text('//go:debug '+setting+'\n\n'+f.read_text())
    for mode in ('workspace','off'):
        for scope in ('gateway','admin','worker'):
            results=[]
            for state in ('legacy','migrated'):
                env=os.environ.copy();env.pop('GODEBUG',None);env['GOWORK']='off' if mode=='off' else str(root/state/'go.work')
                out=root/(state+'-'+mode+'-'+scope)
                subprocess.run(['go','build','-o',str(out),'.'],cwd=root/state/scope,env=env,check=True)
                results.append(json.loads(subprocess.check_output([str(out)],env=env,stderr=subprocess.DEVNULL)))
            retained=sorted(line.removeprefix('//go:debug ') for line in (migrated/scope/'main.go').read_text().splitlines() if line.startswith('//go:debug '))
            rows.append(dict(mode=mode,scope=scope,legacy=results[0],migrated=results[1],retained=retained,equivalent=results[0]==results[1]))
pathlib.Path('/app/answer.json').write_text(json.dumps({'rows':rows})+'\n')
PY
