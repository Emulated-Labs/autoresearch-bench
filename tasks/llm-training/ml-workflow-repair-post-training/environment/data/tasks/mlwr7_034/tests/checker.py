import os, stat, json
p='/app/out/ddp_sync.json'
try:
    for parent in ('/app', '/app/out'):
        if not stat.S_ISDIR(os.lstat(parent).st_mode): raise ValueError('invalid parent')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode): raise ValueError('not a regular file')
        data=f.read(4097)
    if len(data)>4096: raise ValueError('too large')
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate field')
            d[k]=v
        return d
    obj=json.loads(data, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
    if type(obj) is not dict or set(obj)!={'divergent_steps','wasted_bytes'}: raise ValueError('schema')
    if type(obj['divergent_steps']) is not list or any(type(x) is not int for x in obj['divergent_steps']) or type(obj['wasted_bytes']) is not int: raise ValueError('types')
    expected=json.load(open('/tests/expected.json'))
    if obj != expected: raise ValueError('incorrect ledger')
    open('/logs/verifier/reward.txt','w').write('1\n')
    open('/logs/verifier/reward.json','w').write('{"reward":1}\n')
    open('/logs/verifier/report.json','w').write('{"result":"correct"}\n')
except Exception as e:
    print('Rejected:', str(e), flush=True)
