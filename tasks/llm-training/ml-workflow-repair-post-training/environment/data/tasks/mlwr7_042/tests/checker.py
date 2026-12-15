import json, os, stat
import numpy as np
from safetensors.numpy import load

def check():
    path='/app/out/model.safetensors'
    for part in ('/app', '/app/out'):
        if not stat.S_ISDIR(os.lstat(part).st_mode): raise ValueError('invalid parent directory')
    fd=os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 2000000 or info.st_size < 8: raise ValueError('invalid file')
        with os.fdopen(fd, 'rb') as f:
            fd=-1
            raw=f.read(2000001)
    finally:
        if fd >= 0: os.close(fd)
    result=load(raw)
    with np.load('/tests/expected.npz', allow_pickle=False) as ref:
        if set(result) != set(ref.files): raise ValueError('incorrect parameter names')
        for key in ref.files:
            a=result[key]; b=ref[key]
            if a.dtype != np.float32 or a.shape != b.shape or not np.isfinite(a).all() or not np.all(np.abs(a-b) <= 1e-6): raise ValueError('incorrect tensor: '+key)
    import torch
    from architecture import Encoder
    torch.set_num_threads(1)
    model=Encoder().eval()
    model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in result.items()}, strict=True)
    with np.load('/tests/cases.npz', allow_pickle=False) as cases, torch.inference_mode():
        for name in ('public', 'private'):
            predicted=model(torch.from_numpy(cases[name])).numpy()
            if not np.all(np.abs(predicted-cases[name+'_out']) <= 1e-4):
                raise ValueError('incorrect encoder output: '+name)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'ok'},f)
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
try: check()
except Exception as e:
    print(str(e), flush=True)
    with open('/logs/verifier/report.json', 'w') as f: json.dump({'failure_class':'submission', 'reason':str(e)}, f)
