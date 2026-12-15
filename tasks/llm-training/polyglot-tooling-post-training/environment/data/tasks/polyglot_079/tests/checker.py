import json, os, stat
from pathlib import Path

def pairs(p):
    d = {}
    for k,v in p:
        if k in d: raise ValueError('duplicate key')
        d[k] = v
    return d

try:
    p = '/app/answer.json'
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 16384: raise ValueError('invalid file')
        data = os.read(fd, 16385)
    finally:
        os.close(fd)
    answer = json.loads(data.decode('utf-8'), object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if answer != expected: raise ValueError('answer does not match the required closure')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/report.json').write_text('{"reason":"correct"}\n')
except Exception as e:
    print('Invalid answer:', str(e), flush=True)
    Path('/logs/verifier/report.json').write_text(json.dumps({'reason':'invalid answer'})+'\n')
