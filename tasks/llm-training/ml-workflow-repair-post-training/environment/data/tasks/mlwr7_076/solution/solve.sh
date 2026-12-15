#!/bin/sh
set -eu
mkdir -p /app/out
OPENBLAS_NUM_THREADS=1 python3 - <<'PY'
import glob, json, os
import numpy as np
base = '/app'
with open(base+'/probe_ids.json') as f: ids = json.load(f)
answer = {}
for run in sorted(glob.glob(base+'/runs/*')):
    valid = []
    for path in sorted(glob.glob(run+'/epoch_*.npy')):
        epoch = int(os.path.basename(path)[6:-4])
        with open(path[:-4]+'.json') as f: these_ids = json.load(f)
        if these_ids != ids: continue
        x = np.load(path).astype(np.float64)
        z = x / np.linalg.norm(x, axis=1, keepdims=True)
        statistic = z.std(axis=0).mean() * np.sqrt(x.shape[1])
        valid.append((epoch, statistic, x))
    result = {'onset': None, 'effective_rank': None}
    for a, b in zip(valid, valid[1:]):
        if a[1] < 0.2 and b[1] < 0.2:
            x = a[2] - a[2].mean(axis=0)
            s = np.linalg.svd(x, compute_uv=False)
            p = s[s > 0] / s.sum()
            rank = np.exp(-np.sum(p*np.log(p)))
            result = {'onset': a[0], 'effective_rank': f'{rank:.6f}'}
            break
    answer[os.path.basename(run)] = result
with open(base+'/out/collapse.json','w') as f: json.dump(answer, f)
PY
