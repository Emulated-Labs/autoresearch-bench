import json, os, stat

def unique(pairs):
    d = {}
    for k,v in pairs:
        if k in d: raise ValueError('duplicate')
        d[k] = v
    return d
try:
    path='/app/answer.json'
    st=os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
    fd=os.open(path,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f: data=f.read(100001)
    answer=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if answer != expected: raise ValueError('answer differs')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'ok'},f)
except Exception as e:
    print('Invalid answer:', str(e), flush=True)
