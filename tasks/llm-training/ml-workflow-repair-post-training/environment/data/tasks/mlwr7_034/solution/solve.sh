#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json, glob
p='/app/run/'
with open(p+'crash.json') as f: end=json.load(f)['opt_step']
seen={}; waste=0
for name in sorted(glob.glob(p+'hook_rank*.jsonl')):
    rank=int(name.split('rank')[1].split('.')[0])
    seen[rank]=set()
    with open(name) as f:
        for line in f:
            h=json.loads(line); seq=h['backward']
            if seq//4>=end: continue
            seen[rank].add(seq)
            if seq%4!=3: waste+=h['elements']*{'torch.float32':4}[h['dtype']]
answer={'divergent_steps':[s for s in range(end) if any(4*s+3 not in seqs for seqs in seen.values())], 'wasted_bytes':waste}
with open('/app/out/ddp_sync.json','w') as f: json.dump(answer,f)
PY
