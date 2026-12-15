import json, stat
from pathlib import Path
out = Path('/logs/verifier')
try:
 p = Path('/app/answer.json')
 st = p.lstat()
 if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
 def pairs(items):
  d = {}
  for k,v in items:
   if k in d: raise ValueError('duplicate field')
   d[k] = v
  return d
 obj = json.loads(p.read_text(), object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('invalid number')))
 expected = json.loads(Path('/tests/expected.json').read_text())
 ok = obj == expected
except Exception as e:
 print('Invalid submission:', str(e))
 ok = False
if not ok: print('Manifest does not match')
(out/'report.json').write_text(json.dumps({'correct':ok}))
(out/'reward.txt').write_text('1\n' if ok else '0\n')
