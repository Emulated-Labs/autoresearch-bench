import json, os, stat
from pathlib import Path
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 16384:
            raise ValueError('answer must be a small regular file')
        raw = os.read(fd, 16385)
    finally:
        os.close(fd)
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d: raise ValueError('duplicate key')
            d[k] = v
        return d
    answer = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if answer != expected: raise ValueError('plan differs')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"failure_class":null}\n')
except Exception as e:
    print('Invalid answer:', str(e)[:200])
