"""Reproducible random initialization; no pretrained assets or training procedure.

    python3 initial_model.py <output folder>
"""
import json,sys,torch
from pathlib import Path
from safetensors.torch import save_file
from tiny_vlm import TinyVLM
C=json.loads(Path(__file__).with_name('contract.json').read_text())
torch.manual_seed(0)
model=TinyVLM().to(dtype=torch.bfloat16)
count=sum(p.numel() for p in model.parameters())
assert count==C['stored_parameters'] and count<=C['parameter_limit'],count
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
save_file(model.state_dict(),root/'model.safetensors')
(root/'weight_schema.json').write_text(json.dumps({k:{'shape':list(v.shape),'dtype':'BF16'} for k,v in model.state_dict().items()},sort_keys=True))
(root/'parameter_count.json').write_text(json.dumps({'stored_parameters':count}))
(root/'config.json').write_text(json.dumps({'model_type':'tiny_vlm','architecture_version':1,'initialization_seed':0}))
