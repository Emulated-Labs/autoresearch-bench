import itertools
import os
import sys
from pathlib import Path
import luigi, yaml
sys.path.insert(0, '/app/pipeline')
from tasks import TrainModel
root = Path('/app')
def tasks(path):
    grid = yaml.safe_load(path.read_text())
    return [TrainModel(lr=lr, depth=d, seed=s, workers=grid['workers'])
            for lr, d, s in itertools.product(grid['lr'], grid['depth'], grid['seed'])]
current = tasks(root / 'sweep_current.yaml')
old_a = tasks(root / 'sweeps_old/a.yaml')
old_b = tasks(root / 'sweeps_old/b.yaml')
selected = current[::3] + current[1::4] + old_a[::2] + old_b[1::2]
(root / 'outputs').mkdir(exist_ok=True)
if not luigi.build(selected, local_scheduler=True, workers=1, detailed_summary=False):
    raise SystemExit('pipeline failed')
(root / 'features.json').unlink()
for base, dirs, files in os.walk(root):
    for name in dirs + files:
        os.utime(os.path.join(base, name), (946684800, 946684800))
