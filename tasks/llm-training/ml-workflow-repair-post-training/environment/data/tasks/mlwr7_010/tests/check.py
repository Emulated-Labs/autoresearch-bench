import json, os, stat
p='/app/out/dag_scores.json'
try:
    directory=os.open('/app/out',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    fd=os.open('dag_scores.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
    os.close(directory)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size>100000: raise ValueError('invalid file')
        data=f.read(100001).decode('utf-8')
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    x=json.loads(data,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('constant')))
    expected=json.load(open('/tests/expected.json'))
    if type(x)!=dict or set(x)!={'tasks','success_rate'} or type(x['tasks'])!=dict or type(x['success_rate'])!=str or set(x['tasks'])!=set(expected['tasks']): raise ValueError('schema')
    for v in x['tasks'].values():
        if type(v)!=dict or set(v)!={'recall','violations','success'} or type(v['recall'])!=str or type(v['violations'])!=int or type(v['success'])!=bool: raise ValueError('schema')
    if x!=expected: raise ValueError('incorrect values')
    open('/logs/verifier/reward.txt','w').write('1\n')
    open('/logs/verifier/reward.json','w').write('{"reward":1}\n')
    open('/logs/verifier/report.json','w').write('{"status":"correct"}\n')
except Exception as e:
    print('Invalid submission:',str(e))
