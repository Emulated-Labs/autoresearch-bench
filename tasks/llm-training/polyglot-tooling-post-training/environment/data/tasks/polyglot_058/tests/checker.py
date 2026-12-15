import json,os,stat
from pathlib import Path
score=0
reason='incorrect or missing inventory'
try:
 p='/app/answer.json'
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  s=os.fstat(f.fileno())
  if not stat.S_ISREG(s.st_mode) or s.st_size>1000000: raise ValueError('invalid file')
  raw=f.read(1000001)
 def pairs(xs):
  d={}
  for k,v in xs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 obj=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if obj==expected: score=1; reason='inventory matches'
except Exception as e:
 reason=str(e)
print(reason,flush=True)
Path('/logs/verifier/reward.json').write_text(json.dumps({'reward':score})+'\n')
Path('/logs/verifier/report.json').write_text(json.dumps({'reason':reason}))
