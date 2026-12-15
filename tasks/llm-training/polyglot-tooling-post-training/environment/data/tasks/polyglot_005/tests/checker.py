import json, stat
from pathlib import Path

def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result: raise ValueError('duplicate key')
        result[k] = v
    return result
reason = 'invalid answer'
score = 0
try:
    p = Path('/app/answer.json')
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_size > 100000:
        raise ValueError('answer must be a small regular file')
    with p.open('rb') as f:
        answer = json.load(f, object_pairs_hook=unique)
    expected = json.loads(Path('/tests/expected.json').read_text())
    if answer != expected: raise ValueError('answer differs from the generation inventory')
    score = 1
    reason = 'correct'
except Exception as e:
    reason = str(e)
print(reason)
Path('/logs/verifier/report.json').write_text(json.dumps({'reason': reason}))
Path('/logs/verifier/reward.txt').write_text(str(score)+'\n')
