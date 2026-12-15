#!/bin/bash
set -euo pipefail
export GOPROXY=file:///opt/proxy GOSUMDB=off GOTOOLCHAIN=local
work=$(mktemp -d)
cp -a /app/anchor-db "$work/project"
chmod -R u+w "$work/project"
mkdir "$work/tool"
cd "$work/tool"
go mod init example.org/toolowner >/dev/null
go get golang.org/x/tools/cmd/stringer@v0.26.0 >/dev/null
(cd "$work/project" && go list -mod=vendor -deps -json ./...) > "$work/runtime.json"
go list -deps -json golang.org/x/tools/cmd/stringer > "$work/tool.json"
go build -o "$work/stringer" golang.org/x/tools/cmd/stringer
(cd "$work/project" && "$work/stringer" -type=State -output=state_string.go)
python3 - "$work" <<'PY'
import json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1])
def modules(name):
    s=(p/name).read_text(); d=json.JSONDecoder(); i=0; result=set()
    while i < len(s):
        while i<len(s) and s[i].isspace(): i+=1
        if i==len(s): break
        x,i=d.raw_decode(s,i); m=x.get('Module')
        if m and not m.get('Main'): result.add(m['Path']+'@'+m['Version'])
    return sorted(result)
line=(p/'project/release.sh').read_text().splitlines()[3].split()
obj={'runtime_modules':modules('runtime.json'),'tool_modules':modules('tool.json'),'producer':line[3:], 'fixture_sha256':hashlib.sha256((p/'project/state_string.go').read_bytes()).hexdigest()}
Path('/app/answer.json').write_text(json.dumps(obj,sort_keys=True)+'\n')
PY
