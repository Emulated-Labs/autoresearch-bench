import json
import os
import stat

def pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError('duplicate key')
        out[key] = value
    return out

try:
    path = '/app/answer.json'
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 16384:
        raise ValueError('answer must be a small regular file')
    with open(path, 'rb') as f:
        data = f.read(16385)
    if len(data) > 16384:
        raise ValueError('answer too large')
    obj = json.loads(data.decode('utf-8'), object_pairs_hook=pairs,
                     parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f:
        expected = json.load(f)
    if obj != expected:
        raise ValueError('answer differs from the ownership and provenance record')
    with open('/logs/verifier/reward.txt', 'w') as f:
        f.write('1\n')
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'status': 'ok'}, f)
except Exception as exc:
    print('Invalid answer:', str(exc))
