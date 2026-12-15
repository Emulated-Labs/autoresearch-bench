import json, os, stat

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('duplicate key')
        out[k]=v
    return out
try:
    p='/app/out/fullsort.json'
    parent=os.lstat('/app/out')
    if not stat.S_ISDIR(parent.st_mode): raise ValueError('invalid directory')
    st=os.lstat(p)
    if not stat.S_ISREG(st.st_mode) or st.st_size>4096: raise ValueError('invalid file')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f: data=f.read(4097)
    if len(data)>4096: raise ValueError('too large')
    actual=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if actual != expected: raise ValueError('metrics do not match')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'success':True},f)
except Exception as e:
    print('Invalid submission:',str(e))
