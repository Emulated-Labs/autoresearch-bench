import json, os, stat
p='/app/out/retention.json'
try:
    if not stat.S_ISDIR(os.lstat('/app/out').st_mode): raise ValueError('invalid output directory')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>4096: raise ValueError('not a small regular file')
        raw=f.read(4097)
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    actual=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid number')))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if actual != expected: raise ValueError('incorrect aggregate')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'accepted'},f)
except Exception as e:
    print('Submission rejected:',type(e).__name__,str(e)[:200],flush=True)
