import json, os, stat
from pathlib import Path

def pairs(items):
    d = {}
    for k, v in items:
        if k in d: raise ValueError('duplicate field')
        d[k] = v
    return d
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_size > 16384: raise ValueError('invalid file')
        data = os.read(fd, 16385)
    finally:
        os.close(fd)
    answer = json.loads(data.decode('utf-8'), object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if answer != expected: raise ValueError('manifest differs')
except Exception as e:
    print('Invalid answer:', str(e)[:200])
else:
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/report.json').write_text('{"failure_class":null,"failed_check":null}\n')
    print('Manifest matches')
