import json, os, stat

def pairs(xs):
    d = {}
    for k, v in xs:
        if k in d: raise ValueError('duplicate key')
        d[k] = v
    return d

try:
    path='/app/out/dice.json'
    for p in ('/app', '/app/out', path):
        s=os.lstat(p)
        if stat.S_ISLNK(s.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(s.st_mode) or s.st_size > 4096: raise ValueError('invalid file')
    with open(path, encoding='utf-8') as f: data=json.load(f, object_pairs_hook=pairs)
    with open('/tests/expected.json') as f: expected=json.load(f)
    if data != expected: raise ValueError('incorrect result')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'pass'}, f)
    print('Correct result')
except Exception as e:
    print('Rejected:', type(e).__name__, str(e)[:200])
