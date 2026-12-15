import json, stat
from pathlib import Path

def check():
    p = Path('/app/answer.json')
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_size > 100000:
        raise ValueError('answer must be a small regular file')
    with p.open('r', encoding='utf-8') as f:
        def unique(pairs):
            d = {}
            for k,v in pairs:
                if k in d: raise ValueError('duplicate key')
                d[k] = v
            return d
        value = json.load(f, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('invalid constant')))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if value != expected: raise ValueError('answer does not match the plan')
    return 1
try:
    reward=check()
except Exception as e:
    print('Answer rejected:', str(e)[:300], flush=True)
    reward=0
Path('/logs/verifier/reward.json').write_text(json.dumps({'reward':reward}))
Path('/logs/verifier/report.json').write_text(json.dumps({'reward':reward}))
