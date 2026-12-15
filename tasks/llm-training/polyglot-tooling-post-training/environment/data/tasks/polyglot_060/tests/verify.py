import json, os, stat

def pairs(p):
    d={}
    for k,v in p:
        if k in d: raise ValueError('duplicate field')
        d[k]=v
    return d
try:
    path='/app/answer.json'
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>200000: raise ValueError('not a small regular file')
        raw=f.read(200001)
    data=json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if data != expected: raise ValueError('graph mismatch')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'reason':'correct'},f)
except Exception as e:
    print('Rejected:', type(e).__name__, str(e)[:200])
