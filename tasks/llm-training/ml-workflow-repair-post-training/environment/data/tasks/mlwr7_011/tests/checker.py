import csv, json, stat
from pathlib import Path
reward = 0
reason = 'invalid submission'
try:
    path = Path('/app/out/parcel_labels.csv')
    for component in [Path('/app/out'),path]:
        if stat.S_ISLNK(component.lstat().st_mode): raise ValueError('symlink')
    if not stat.S_ISDIR(path.parent.stat().st_mode): raise ValueError('parent')
    if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > 1000000: raise ValueError('file type or size')
    with path.open(encoding='utf-8', newline='') as f: data = list(csv.reader(f, strict=True))
    with open('/tests/expected.csv',encoding='utf-8',newline='') as f: expected = list(csv.reader(f, strict=True))
    if data != expected: raise ValueError('table differs')
    reward = 1
    reason = 'correct'
except Exception as e:
    reason = str(e)[:300]
print(reason, flush=True)
Path('/logs/verifier/reward.txt').write_text(str(reward)+'\n')
Path('/logs/verifier/report.json').write_text(json.dumps({'reason':reason}))
