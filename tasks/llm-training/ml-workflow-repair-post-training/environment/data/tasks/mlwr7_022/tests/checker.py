import json, os, stat
p='/app/out/shadow_report.json'
try:
    st=os.lstat(p)
    if not stat.S_ISREG(st.st_mode) or st.st_size>65536 or os.path.islink('/app/out'): raise ValueError('not a regular bounded file')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f: data=f.read(65537)
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    obj=json.loads(data,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected=json.load(open('/tests/expected.json'))
    if type(obj)!=dict or set(obj)!={'pairs','disagreement','missing_shadow'} or type(obj['pairs'])!=int or type(obj['missing_shadow'])!=int or type(obj['disagreement'])!=dict or any(type(k)!=str or type(v)!=str for k,v in obj['disagreement'].items()) or obj!=expected: raise ValueError('incorrect report')
except Exception as e:
    print('Rejected:',e)
else:
    open('/logs/verifier/reward.txt','w').write('1\n')
    open('/logs/verifier/report.json','w').write('{"result":"correct"}\n')
