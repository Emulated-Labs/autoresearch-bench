#!/bin/bash
set -eu
mkdir -p /app/out
python3 - <<'PY'
import numpy as np
from safetensors.numpy import save_file
w=np.load('/app/weights.npz',allow_pickle=False)
out={}
for k in w.files:
    if k=='position' or any('.attention.'+p+'_proj.' in k for p in ('query','key','value')):
        continue
    v=w[k]
    if k in ('conv1.weight','conv2.weight'):
        v=v.transpose(0,2,1)
    out[k]=np.ascontiguousarray(v)
for i in range(2):
    for kind in ('weight','bias'):
        out[f'blocks.{i}.attention.in_proj_{kind}']=np.concatenate([w[f'blocks.{i}.attention.{p}_proj.{kind}'] for p in ('query','key','value')])
save_file(out,'/app/out/model.safetensors')
PY
