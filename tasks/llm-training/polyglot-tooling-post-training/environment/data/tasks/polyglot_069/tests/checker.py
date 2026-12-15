import json, os, stat
from pathlib import Path
score=0
reason='invalid answer'
try:
 p=Path('/app/answer.json'); st=p.lstat()
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('not a small regular file')
 def pairs(x):
  d={}
  for k,v in x:
   if k in d: raise ValueError('duplicate field')
   d[k]=v
  return d
 value=json.loads(p.read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if value==expected: score=1; reason='correct'
except Exception as e: reason=str(e)
print(reason)
Path('/logs/verifier/report.json').write_text(json.dumps({'reason':reason}))
Path('/logs/verifier/reward.txt').write_text(str(score)+'\n')
