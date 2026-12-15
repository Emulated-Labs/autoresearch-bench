import json,os,stat

def unique(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError('duplicate key')
        d[k]=v
    return d
try:
    path='/app/out/iqm.json'
    for p in ['/app','/app/out',path]:
        s=os.lstat(p)
        if stat.S_ISLNK(s.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(s.st_mode) or s.st_size>4096: raise ValueError('file type or size')
    with open(path,'rb') as f: data=f.read(4097)
    value=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f: expected=json.load(f)
    if value != expected: raise ValueError('result differs')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'success':True},f)
except Exception as e:
    print('Submission rejected:',str(e),flush=True)
