import json, os, re, stat
from pathlib import Path

EXPECTED = {'atlas': {'pro_auc_0.3': '0.447883', 'image_auroc': '0.594427'}, 'boreal': {'pro_auc_0.3': '0.345262', 'image_auroc': '0.511094'}}

def pairs(items):
    d = {}
    for k,v in items:
        if k in d: raise ValueError('duplicate key')
        d[k]=v
    return d

def check():
    try:
        path = Path('/app/out/anomaly_eval.json')
        for p in [Path('/app/out'), path]:
            s=p.lstat()
            if stat.S_ISLNK(s.st_mode): raise ValueError('symlink')
        if not stat.S_ISREG(path.lstat().st_mode): raise ValueError('not a regular file')
        fd=os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode): raise ValueError('not a regular file')
            data=f.read(4097)
        if len(data)>4096: raise ValueError('file too large')
        obj=json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
        if obj != EXPECTED: raise ValueError('values or keys differ')
        return True, 'correct'
    except Exception as e:
        return False, 'invalid answer: '+str(e)[:300]

ok, reason=check()
print(reason, flush=True)
Path('/logs/verifier/report.json').write_text(json.dumps({'reason':reason, 'failure_class':None if ok else 'submission_failure'}))
Path('/logs/verifier/reward.txt').write_text('1\n' if ok else '0\n')
