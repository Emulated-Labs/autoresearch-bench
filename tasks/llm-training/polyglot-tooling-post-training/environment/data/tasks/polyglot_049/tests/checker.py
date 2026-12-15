import json, os, stat
from pathlib import Path

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('duplicate key')
        out[k]=v
    return out

def typed_equal(a,b):
    if type(a) is not type(b): return False
    if isinstance(a,dict): return a.keys()==b.keys() and all(typed_equal(a[k],b[k]) for k in b)
    if isinstance(a,list): return len(a)==len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    return a==b
try:
    fd=os.open('/app/answer.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
        data=f.read(100001)
    obj=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected=json.loads(Path('/tests/expected.json').read_text())
    if not typed_equal(obj,expected): raise ValueError('matrix differs')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/report.json').write_text('{"status":"accepted"}\n')
except Exception as e:
    print('Rejected:',str(e)[:200],flush=True)
