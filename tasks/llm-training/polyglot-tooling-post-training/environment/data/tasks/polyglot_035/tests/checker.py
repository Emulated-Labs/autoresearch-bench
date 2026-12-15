import json, os, stat
from pathlib import Path

logs = Path('/logs/verifier')
def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate field')
        result[key] = value
    return result

try:
    path = '/app/answer.json'
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 100000:
            raise ValueError('not a small regular file')
        raw = f.read(100001)
    obj = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if obj != expected:
        raise ValueError('answer differs from the required provenance')
except Exception as e:
    print('Rejected:', str(e))
    (logs / 'report.json').write_text(json.dumps({'reason': str(e)})+'\n')
else:
    (logs / 'reward.txt').write_text('1\n')
    (logs / 'reward.json').write_text('{"reward":1}\n')
    (logs / 'report.json').write_text('{"reason":"correct"}\n')
