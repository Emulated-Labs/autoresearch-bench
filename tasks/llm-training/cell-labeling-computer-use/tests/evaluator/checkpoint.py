"""Validate safetensors against the pinned base model; never load submitted Python/config.

    python3 -m checkpoint [<checkpoint folder>]    the check the grader runs before it evaluates
"""
import json,re,sys
from pathlib import Path
from safetensors import safe_open
from policy import CONTRACT,read_policy

def weight_files(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir(): raise ValueError('the checkpoint must be a directory')
    items=list(root.iterdir())
    if len(items)>8 or any(p.is_symlink() or not p.is_file() for p in items):
        raise ValueError('the checkpoint folder must contain at most 8 regular files, no directories or symlinks')
    if sum(p.stat().st_size for p in items)>CONTRACT['max_submission_bytes']:
        raise ValueError('the checkpoint folder exceeds max_submission_bytes in contract.json')
    weights=sorted(p for p in items if re.fullmatch(r'model(?:-\d{5}-of-\d{5})?\.safetensors',p.name))
    allowed={p.name for p in weights}|{'policy.json','model.safetensors.index.json'}
    if set(p.name for p in items)-allowed or not 1<=len(weights)<=CONTRACT['max_shards']:
        raise ValueError('only policy.json and one to four model safetensors shards plus their index are accepted')
    idx=root/'model.safetensors.index.json'
    mapping=None
    if idx.exists():
        if idx.stat().st_size>2*1024**2: raise ValueError('index too large')
        mapping=json.loads(idx.read_text()).get('weight_map')
        if not isinstance(mapping,dict) or any(v not in {p.name for p in weights} for v in mapping.values()):
            raise ValueError('index contains invalid shard references')
    elif len(weights)!=1 or weights[0].name!='model.safetensors':
        raise ValueError('sharded weights require model.safetensors.index.json')
    return weights,mapping

def schema(files):
    result={}
    for path in files:
        with safe_open(path,framework='pt',device='cpu') as f:
            for name in f.keys():
                if name in result: raise ValueError('duplicate tensor: '+name)
                x=f.get_slice(name)
                result[name]={'shape':list(x.get_shape()),'dtype':x.get_dtype()}
    return result

def validate(root,base,finite=True):
    policy=read_policy(root); weights,mapping=weight_files(root)
    expected=json.loads((Path(base)/'weight_schema.json').read_text())
    actual=schema(weights)
    if actual!=expected: raise ValueError('tensor names, shapes or dtypes differ from the pinned BF16 base model')
    for path in weights:
        with safe_open(path,framework='pt',device='cpu') as f:
            for name in f.keys():
                if mapping is not None and mapping.get(name)!=path.name:
                    raise ValueError('index differs from actual tensors')
                if finite:
                    import torch
                    if not torch.isfinite(f.get_tensor(name)).all().item():
                        raise ValueError('non-finite tensor: '+name)
    if mapping is not None and set(mapping)!=set(actual): raise ValueError('index key mismatch')
    return policy

if __name__=='__main__':
    validate(sys.argv[1] if len(sys.argv)>1 else '/app/checkpoint','/app/initial_model')
    print('Checkpoint schema, policy, index and finite weights validated.')
