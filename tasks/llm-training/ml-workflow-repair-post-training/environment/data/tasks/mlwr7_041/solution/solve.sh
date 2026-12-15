#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import glob, json, math, os, re
with open('/app/trainer_state.json') as f:
    coefficient = json.load(f)['center_rewards_coefficient']
rows = []
for path in glob.glob('/app/ckpt-*/eval_rewards.jsonl'):
    step = int(re.search(r'ckpt-(\d+)/', path).group(1))
    seen = set()
    acc, losses, centers = [], [], []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            if item['pair_id'] in seen:
                continue
            seen.add(item['pair_id'])
            a, b, m = (item[k] for k in ('chosen_reward', 'rejected_reward', 'margin'))
            acc.append(1.0 if a > b else 0.5 if a == b else 0.0)
            x = a - b - m
            losses.append(max(-x, 0.0) + math.log1p(math.exp(-abs(x))))
            centers.append((a + b) ** 2)
    accuracy = math.fsum(acc) / len(acc)
    loss = math.fsum(losses) / len(losses) + coefficient * math.fsum(centers) / len(centers)
    rows.append((step, accuracy, loss))
rows.sort()
best = min(rows, key=lambda t: (-t[1], t[2], t[0]))[0]
out = {'checkpoints': [{'step': s, 'accuracy': f'{a:.6f}', 'loss': f'{l:.6f}'} for s, a, l in rows], 'best_step': best}
os.makedirs('/app/out', exist_ok=True)
with open('/app/out/eval.json', 'w') as f:
    json.dump(out, f)
    f.write('\n')
PY
