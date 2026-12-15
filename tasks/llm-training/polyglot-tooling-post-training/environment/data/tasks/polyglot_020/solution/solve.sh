#!/bin/sh
set -eu
cd /app/project
printf '\nprotoc-bin-vendored = "=3.2.0"\n' >> model/Cargo.toml
cat > model/build.rs <<'RUST'
fn main() {
    std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path().unwrap());
    prost_build::compile_protos(&["proto/device.proto"], &["proto"]).unwrap();
}
RUST
cargo metadata --offline --format-version 1 > /tmp/metadata.json
python3 - <<'PY'
import json, tomllib, hashlib
m=json.load(open('/tmp/metadata.json'))
l=tomllib.load(open('Cargo.lock','rb'))
checks={(p['name'],p['version']):p.get('checksum','-') for p in l['package']}
packages={p['id']:p for p in m['packages']}
nodes={n['id']:n for n in m['resolve']['nodes']}
def record(i):
 p=packages[i]; return (p['name'],p['version'],p['source'] or 'workspace',checks[(p['name'],p['version'])])
targets=[]; union=set()
for name in ['device-server','device-simulator']:
 root=next(p['id'] for p in m['packages'] if p['name']==name)
 seen=set(); todo=[root]
 while todo:
  x=todo.pop()
  if x in seen: continue
  seen.add(x); todo.extend(nodes[x]['dependencies'])
 records=sorted(record(x) for x in seen); union.update(records)
 targets.append({'name':name,'closure':[dict(zip(('name','version','source','integrity'),r)) for r in records]})
payload=''.join('\t'.join(r)+'\n' for r in sorted(union)).encode()
json.dump({'targets':targets,'lock_digest':hashlib.sha256(payload).hexdigest()},open('/app/answer.json','w'))
PY
