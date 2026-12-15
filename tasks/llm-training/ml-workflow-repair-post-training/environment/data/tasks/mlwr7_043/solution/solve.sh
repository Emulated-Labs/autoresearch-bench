#!/bin/bash
set -eu
cd /app
python3 - <<'PY'
import json, pathlib, pickle
folder = pathlib.Path('/app/submitit_logs')
successes = []
for submitted in folder.glob('*_submitted.pkl'):
    job = submitted.name.removesuffix('_submitted.pkl')
    result = folder / (job + '_0_result.pkl')
    if not result.exists():
        continue
    with result.open('rb') as f:
        status, value = pickle.load(f)
    if status != 'success':
        continue
    with submitted.open('rb') as f:
        config = pickle.load(f).kwargs
    successes.append((config['lr'], config['max_depth'], job))
successes.sort()
with open('/app/out/ledger.json', 'w') as f:
    json.dump([job for lr, depth, job in successes], f)
    f.write('\n')
PY
