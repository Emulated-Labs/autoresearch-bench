#!/bin/sh
set -eu
cd /app/sdk
python3 - <<'PY'
import json, hashlib
from pathlib import Path
schema = json.loads(Path('schema/events.json').read_text())
b = json.dumps(schema, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
pkg = json.loads(Path('package.json').read_text())
answer = {'identity': hashlib.sha256(b).hexdigest(), 'producers': pkg['scripts']['release'].split(' && '), 'inputs': sorted(['schema/events.json','scripts/schema.js','native/src/lib.rs','native/src/schema.rs','scripts/types.js','dist/schema.json','scripts/wrapper.js','src/index.js']), 'packed': sorted(pkg['files'])}
Path('/app/answer.json').write_text(json.dumps(answer)+'\n')
PY
