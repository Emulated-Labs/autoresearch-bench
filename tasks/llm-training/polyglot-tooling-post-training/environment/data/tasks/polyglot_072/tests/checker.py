import json, os, stat

def pairs(p):
    d={}
    for k,v in p:
        if k in d: raise ValueError('duplicate key')
        d[k]=v
    return d
try:
    fd=os.open('/app/answer.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    st=os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
    with os.fdopen(fd,'rb') as f: actual=json.load(f,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f: expected=json.load(f)
    ok=actual==expected
    reason='correct' if ok else 'answer differs'
except Exception as e:
    ok=False
    reason='invalid answer: '+str(e)[:200]
print(reason)
with open('/logs/verifier/report.json','w') as f: json.dump({'reason':reason},f)
with open('/logs/verifier/reward.txt','w') as f: f.write('1\n' if ok else '0\n')
