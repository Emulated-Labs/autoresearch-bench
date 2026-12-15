import json, os, stat
from pathlib import Path

def pairs(items):
    d = {}
    for k, v in items:
        if k in d: raise ValueError('duplicate key')
        d[k] = v
    return d

def invalid_constant(x):
    raise ValueError('nonfinite number')

def same(a,b):
    if type(a) is not type(b): return False
    if isinstance(b,dict): return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
    if isinstance(b,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

try:
    p='/app/answer.json'
    fd=os.open(p, os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size>100000: raise ValueError('invalid file')
        data=f.read(100001)
    result=json.loads(data,object_pairs_hook=pairs,parse_constant=invalid_constant)
    expected=json.loads(Path('/tests/expected.json').read_text())
    if not same(result,expected): raise ValueError('answer differs')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"accepted"}\n')
    print('Answer accepted')
except Exception as e:
    print('Answer rejected:',type(e).__name__,str(e)[:200])
