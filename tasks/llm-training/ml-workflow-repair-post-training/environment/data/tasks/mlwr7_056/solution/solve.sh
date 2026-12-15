#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import json
from pathlib import Path
from learner_reader import load

classes = []
for name in ('a', 'b', 'c'):
    learner = load('/app/exports/' + name + '/export.pkl')
    loader = learner.dls.loaders[0]
    classes.append(loader.dataset.tls.items[1].tfms.fs.items[1].vocab.items.items)
Path('/app/out/classes.json').write_text(json.dumps(classes) + '\n')
PY
