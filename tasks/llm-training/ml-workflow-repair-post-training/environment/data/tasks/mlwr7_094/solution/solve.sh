#!/bin/bash
set -eu
cd /app
python3 - <<'PY'
import gguf
import numpy as np
from safetensors.numpy import load_file
from pathlib import Path

names = {
    'token_embd.weight': 'model.embed_tokens.weight',
    'output_norm.weight': 'model.norm.weight',
    'output.weight': 'lm_head.weight',
    'blk.0.attn_q.weight': 'model.layers.0.self_attn.q_proj.weight',
    'blk.0.attn_v.weight': 'model.layers.0.self_attn.v_proj.weight',
    'blk.0.ffn_norm.weight': 'model.layers.0.post_attention_layernorm.weight',
}
source = load_file('/app/model.safetensors')
tensors = gguf.GGUFReader('/app/model.gguf').tensors
bad = [t.name for t in tensors if not np.array_equal(t.data, source[names[t.name]])]
Path('/app/bad_tensors.txt').write_text(''.join(name + '\n' for name in bad))
PY
