#!/bin/bash
set -euo pipefail
mkdir -p /app/out
python3 - <<'PY'
import json, torch
from safetensors.torch import save_file
with open('/app/adapter/adapter_config.json') as f: c=json.load(f)
with open('/app/base/config.json') as f: b=json.load(f)
w=torch.load('/app/adapter/checkpoint.pt',map_location='cpu',weights_only=True)
x=w['embedding.weight']
x=torch.nn.functional.linear(x,w['transform.0.weight'],w['transform.0.bias']).tanh()
x=torch.nn.functional.linear(x,w['transform.2.weight'],w['transform.2.bias'])
x=x.reshape(c['num_virtual_tokens'],2*c['num_layers'],b['num_key_value_heads'],b['hidden_size']//b['num_attention_heads']).permute(1,2,0,3)
save_file({f'layer.{i}.{k}':x[2*i+j].contiguous() for i in range(c['num_layers']) for j,k in enumerate(('key','value'))},'/app/out/prefix.safetensors')
PY
