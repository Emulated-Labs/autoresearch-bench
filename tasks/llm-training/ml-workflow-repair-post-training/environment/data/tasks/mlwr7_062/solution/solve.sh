#!/bin/bash
set -euo pipefail
cd /app
sed 's/helm upgrade --install/helm template/' ci/deploy.sh > /tmp/render-release.sh
bash /tmp/render-release.sh > /tmp/render-release.yaml
python3 - <<'PY'
import json
from pathlib import Path
for line in Path('/tmp/render-release.yaml').read_text().splitlines():
    if line.strip().startswith('effective-values.json:'):
        values=json.loads(json.loads(line.split(':',1)[1].strip()))
        result=[values['replicaCount'], values['resources']['limits']['cpu'], values['resources']['limits']['memory'], values['model']['uri']]
        Path('/app/out').mkdir(exist_ok=True)
        Path('/app/out/effective.json').write_text(json.dumps(result, indent=2)+'\n')
        break
else: raise RuntimeError('values not found')
PY
