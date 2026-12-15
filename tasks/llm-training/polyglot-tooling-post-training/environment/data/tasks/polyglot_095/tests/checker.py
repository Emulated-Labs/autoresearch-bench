import json, os, stat
try:
    path='/app/answer.json'
    fd=os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 100000:
            raise ValueError('invalid artifact')
        with os.fdopen(fd,'rb') as f:
            fd=-1
            data=f.read(100001)
    finally:
        if fd >= 0: os.close(fd)
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    value=json.loads(data, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    expected=json.load(open('/tests/expected.json'))
    if value != expected: raise ValueError('answer differs')
except Exception as e:
    print('Answer rejected:',str(e)[:200],flush=True)
else:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'result':'correct'},f)
