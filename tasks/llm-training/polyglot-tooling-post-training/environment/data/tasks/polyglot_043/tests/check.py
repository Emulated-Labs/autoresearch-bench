import json
import os
import stat

try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_size > 100000:
        raise ValueError('invalid answer file')
    with os.fdopen(fd, 'rb') as f:
        data = f.read(100001)
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError('duplicate key')
            out[k] = v
        return out
    answer = json.loads(data, object_pairs_hook=unique)
    with open('/tests/expected.json') as f:
        expected = json.load(f)
    if answer != expected:
        raise ValueError('answer does not match the required closure')
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'valid': True}, f)
    with open('/logs/verifier/reward.txt', 'w') as f:
        f.write('1\n')
except Exception as e:
    print('invalid answer:', str(e))
