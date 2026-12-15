#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv, json, math
from collections import defaultdict
from pathlib import Path
root = Path('/app')
with (root/'data/test.csv').open() as f:
    rows = list(csv.DictReader(f))
with (root/'thresholds.json').open() as f:
    thresholds = json.load(f)
models, between_values = {}, {}
for name in ('logistic', 'gbm', 'forest'):
    with (root/'preds'/f'{name}.csv').open() as f:
        scores = {r['row_id']: float(r['score']) for r in csv.DictReader(f)}
    benefits = [int(scores[r['row_id']] >= thresholds[name]) - int(r['label']) + 1 for r in rows]
    mean = sum(benefits) / len(benefits)
    groups = defaultdict(list)
    for row, benefit in zip(rows, benefits):
        groups[row['sex'], row['race']].append(benefit)
    def term(x):
        return (x / mean) * math.log(x / mean) if x else 0
    total = sum(map(term, benefits)) / len(benefits)
    between = sum(len(g) * term(sum(g) / len(g)) for g in groups.values()) / len(benefits)
    between_values[name] = between
    models[name] = {k: f'{v:.8f}' for k, v in [('total', total), ('between', between), ('within', total-between)]}
result = {'models': models, 'ranking': sorted(between_values, key=lambda n: (-between_values[n], n))}
with (root/'out/theil.json').open('w') as f:
    json.dump(result, f)
PY
