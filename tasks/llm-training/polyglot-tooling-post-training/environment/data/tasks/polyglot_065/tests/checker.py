import json, os, stat

def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate key')
        result[k] = v
    return result
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 65536:
            raise ValueError('invalid file')
        data = f.read(65537)
    actual = json.loads(data.decode('utf-8'), object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    with open('/tests/expected.json') as f:
        expected = json.load(f)
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('plan differs')
    with open('/logs/verifier/reward.json', 'w') as f:
        json.dump({'reward': 1}, f)
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'status':'ok'}, f)
except Exception as e:
    print('Invalid submission:', type(e).__name__, str(e)[:200], flush=True)
