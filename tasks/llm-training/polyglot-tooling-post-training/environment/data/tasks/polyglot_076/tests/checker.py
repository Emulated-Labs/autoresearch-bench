import json, os, stat
from pathlib import Path
try:
    p='/app/answer.json'
    fd=os.open(p,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
        raw=f.read(100001)
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    answer=json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    expected=json.loads(Path('/tests/expected.json').read_text())
    if answer != expected: raise ValueError('answer differs')
    Path('/logs/verifier/reward.json').write_text('{"reward":1.0}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
except Exception as e:
    print('Submission rejected:',str(e)[:200],flush=True)
