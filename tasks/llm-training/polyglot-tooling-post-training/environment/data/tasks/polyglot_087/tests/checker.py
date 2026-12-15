import json, os, stat
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size > 16384:
            raise ValueError('not a small regular file')
        data = f.read(16385)
    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k] = v
        return d
    obj = json.loads(data, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected = json.load(f)
    if obj != expected: raise ValueError('incorrect answer')
    with open('/logs/verifier/reward.txt', 'w') as f: f.write('1\n')
    with open('/logs/verifier/report.json', 'w') as f: json.dump({'failed_check': None}, f)
except Exception as e:
    print('Answer rejected:', str(e)[:500], flush=True)
