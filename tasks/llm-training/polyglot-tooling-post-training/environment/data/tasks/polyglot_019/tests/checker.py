import json, os, stat
try:
    p='/app/answer.json'
    s=os.lstat(p)
    if not stat.S_ISREG(s.st_mode) or s.st_size>65536: raise ValueError('invalid file')
    with open(p,'rb') as f: data=f.read(65537)
    def pairs(xs):
        d={}
        for k,v in xs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    def invalid(x): raise ValueError('invalid constant')
    actual=json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=invalid)
    with open('/tests/expected.json') as f: expected=json.load(f)
    if type(actual)!=dict or actual!=expected: raise ValueError('matrix differs')
    def types(a,b):
        if type(a) is not type(b): return False
        if isinstance(a,dict): return all(types(a[k],v) for k,v in b.items())
        if isinstance(a,list): return len(a)==len(b) and all(types(x,y) for x,y in zip(a,b))
        return True
    if not types(actual,expected): raise ValueError('incorrect types')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'accepted'},f)
except Exception as e:
    print('Rejected:',str(e))
