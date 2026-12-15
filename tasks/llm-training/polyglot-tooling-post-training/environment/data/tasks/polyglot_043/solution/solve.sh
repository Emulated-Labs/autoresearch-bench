#!/bin/sh
set -eu
python3 - <<'PY'
import tomllib,json,hashlib
with open('/app/channel.toml','rb') as f: d=tomllib.load(f)
result=[]
for target,names in [('x86_64-unknown-linux-gnu',['cargo','rust-std','rustc','rustfmt-preview']),('wasm32-unknown-unknown',['rust-std'])]:
    closure=[]
    for name in names:
        p=d['pkg'][name]; q=p['target'][target]
        closure.append(dict(name=name,version=p['version'],source=q['xz_url'],integrity=q['xz_hash']))
    result.append(dict(target=target,closure=closure))
encoded=json.dumps(result,sort_keys=True,separators=(',',':')).encode()
with open('/app/answer.json','w') as f: json.dump(dict(targets=result,lock_digest=hashlib.sha256(encoded).hexdigest()),f)
PY
