#!/bin/bash
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R /app/project "$work/project"
chmod -R u+w "$work/project"
python3 - "$work" <<'PY'
import hashlib, json, os, pathlib, subprocess, sys
w = pathlib.Path(sys.argv[1]); p = w/'project'
def build(profile, name):
    d = w/name
    subprocess.run(['python3',str(p/'build.py'),profile,str(d)],check=True)
    out = subprocess.check_output(['nm','-D','--defined-only',str(d/'libvault_ridge.so')],text=True)
    symbols = sorted(line.split()[-1] for line in out.splitlines() if 'vault_' in line.split()[-1])
    return {'symbols':symbols,'header_sha256':hashlib.sha256((d/'vault_ridge.h').read_bytes()).hexdigest()}
dev=build('dev','dev'); release=build('release','release')
a=p/'abi.toml'; a.write_text(a.read_text().replace('vr7_', 'edge_'))
mutated=build('release','mutated')
result={'profiles':{'dev':dev,'release':release},'mutated':mutated,'order':['manifest','c_header','rust_library','go_consumer']}
pathlib.Path('/app/answer.json').write_text(json.dumps(result)+'\n')
PY
