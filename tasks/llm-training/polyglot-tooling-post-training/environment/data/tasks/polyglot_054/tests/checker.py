import json, os, stat
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size > 100000: raise ValueError('invalid file')
        data = f.read(100001).decode('utf-8')
    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k] = v
        return d
    answer = json.loads(data, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f: expected = json.load(f)
    if answer != expected: raise ValueError('plan differs')
    with open('/logs/verifier/reward.txt', 'w') as f: f.write('1\n')
    with open('/logs/verifier/report.json', 'w') as f: json.dump({'status':'ok'}, f)
except Exception as e:
    print('Invalid answer:', str(e)[:200])
