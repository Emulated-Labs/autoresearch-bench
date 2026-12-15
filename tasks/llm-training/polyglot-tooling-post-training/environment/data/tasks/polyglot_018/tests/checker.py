import json, os, stat
from pathlib import Path

def pairs(items):
    result = {}
    for k,v in items:
        if k in result: raise ValueError('duplicate key')
        result[k] = v
    return result
try:
    fd = os.open('/app/answer.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
    with os.fdopen(fd, 'rb') as f: actual = json.loads(f.read(), object_pairs_hook=pairs)
    expected = json.loads(Path('/tests/expected.json').read_text())
    if actual != expected: raise ValueError('matrix differs')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"accepted"}\n')
except Exception as e:
    print('Matrix rejected:', str(e), flush=True)
