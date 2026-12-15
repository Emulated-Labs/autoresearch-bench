#!/bin/bash
set -eu
cd /app/workspace
cargo package --list --offline --manifest-path reef-macro/Cargo.toml > /tmp/members.txt
cargo run --quiet --offline -p consumer > /tmp/consumer.txt
python3 - <<'PY'
import hashlib,json,pathlib,re
p=pathlib.Path('reef-macro/src/lib.rs')
rel=re.search(r'include_str!\("([^"]+)"\)',p.read_text()).group(1)
target=(p.parent/rel).resolve()
result={'members':sorted(pathlib.Path('/tmp/members.txt').read_text().splitlines()),'input':str(target.relative_to(pathlib.Path.cwd())),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'output':pathlib.Path('/tmp/consumer.txt').read_text().removesuffix('\n')}
pathlib.Path('/app/answer.json').write_text(json.dumps(result)+'\n')
PY
