import json, os, stat
try:
    path = '/app/out/cache_audit.json'
    for component in ('/app', '/app/out', path):
        st = os.lstat(component)
        if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 1000000: raise ValueError('invalid file')
    with open(path, 'rb') as f: raw = f.read(1000001)
    def pairs(items):
        d = {}
        for k,v in items:
            if k in d: raise ValueError('duplicate field')
            d[k] = v
        return d
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected = json.load(f)
    if type(value) is not dict or set(value) != set(expected) or value != expected: raise ValueError('audit mismatch')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'ok'},f)
except Exception as e:
    print('Invalid audit:', str(e)[:200], flush=True)
