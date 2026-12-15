import json,os,stat
from pathlib import Path

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d
try:
 p=Path('/app/answer.json'); st=p.lstat()
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: raw=f.read(100001)
 obj=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if obj!=expected: raise ValueError('answer differs')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
except Exception as e:
 print('Invalid answer:',str(e)[:200],flush=True)
