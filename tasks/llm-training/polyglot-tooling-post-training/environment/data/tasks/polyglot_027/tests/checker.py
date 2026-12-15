import json, os, stat

def pairs(items):
    d = {}
    for k, v in items:
        if k in d: raise ValueError('duplicate key')
        d[k] = v
    return d

try:
    p = '/app/answer.json'
    s = os.lstat(p)
    if not stat.S_ISREG(s.st_mode) or s.st_size > 100000: raise ValueError('invalid file')
    with open(p, 'rb') as f:
        obj = json.loads(f.read(100001).decode('utf-8'), object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected = json.load(f)
    if obj != expected: raise ValueError('inventory does not match')
    with open('/logs/verifier/reward.txt', 'w') as f: f.write('1\n')
    with open('/logs/verifier/report.json', 'w') as f: json.dump({'failure_class': None, 'failed_check': None}, f)
except Exception as e:
    print('Invalid submission:', str(e)[:200], flush=True)
