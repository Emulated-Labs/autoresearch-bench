#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import itertools, json, sys
from pathlib import Path
import yaml
sys.path.insert(0, '/app/pipeline')
from tasks import TrainModel
root = Path('/app')
grid = yaml.safe_load((root / 'sweep_current.yaml').read_text())
tasks = {}
for lr, depth, seed in itertools.product(grid['lr'], grid['depth'], grid['seed']):
    task = TrainModel(lr=lr, depth=depth, seed=seed, workers=grid['workers'])
    tasks[task.task_id + '.json'] = {'lr': lr, 'depth': depth, 'seed': seed}
files = {x.name for x in (root / 'outputs').iterdir() if x.is_file()}
result = {'mapped': {name: tasks[name] for name in sorted(files & tasks.keys())},
          'orphans': sorted(files - tasks.keys()), 'gaps': sorted(tasks.keys() - files)}
(root / 'out/report.json').write_text(json.dumps(result, indent=2) + '\n')
PY
