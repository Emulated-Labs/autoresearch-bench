import json, stat
from pathlib import Path
try:
    p = Path('/app/out/effective.json')
    if not stat.S_ISDIR(p.parent.lstat().st_mode):
        raise ValueError('artifact parent is not a directory')
    st = p.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size > 65536:
        raise ValueError('artifact is not a small regular file')
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result: raise ValueError('duplicate key')
            result[k] = v
        return result
    def invalid(x): raise ValueError('non-finite number')
    actual = json.loads(p.read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=invalid)
    expected = json.loads(Path('/tests/expected.json').read_text())
    if json.dumps(actual, sort_keys=True, separators=(',', ':'), allow_nan=False) != json.dumps(expected, sort_keys=True, separators=(',', ':')):
        raise ValueError('values differ')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/report.json').write_text(json.dumps({'status': 'accepted'}))
except Exception as e:
    print('Invalid submission:', str(e), flush=True)
    Path('/logs/verifier/report.json').write_text(json.dumps({'status': 'rejected', 'reason': str(e)[:200]}))
