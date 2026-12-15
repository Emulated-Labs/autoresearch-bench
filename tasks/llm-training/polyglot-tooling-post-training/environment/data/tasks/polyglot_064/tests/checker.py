import json, os, stat
try:
    path='/app/answer.json'
    st=os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 1000000: raise ValueError('invalid file')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f: raw=f.read(1000001)
    def object_pairs(pairs):
        out={}
        for k,v in pairs:
            if k in out: raise ValueError('duplicate key')
            out[k]=v
        return out
    answer=json.loads(raw,object_pairs_hook=object_pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if answer != expected: raise ValueError('graph differs')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'reward':1,'status':'ok'},f)
except Exception as e:
    print('Submission rejected:',str(e))
