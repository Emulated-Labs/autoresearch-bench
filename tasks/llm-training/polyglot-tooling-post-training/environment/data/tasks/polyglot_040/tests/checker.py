import json,os,stat
from pathlib import Path
try:
 p='/app/answer.json'
 st=os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: raw=f.read(100001)
 def pairs(p):
  d={}
  for k,v in p:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 actual=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if actual!=expected: raise ValueError('answer differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/report.json').write_text('{"status":"ok"}')
except Exception as e:
 print('Invalid answer:',str(e)[:200])
 Path('/logs/verifier/report.json').write_text('{"status":"invalid answer"}')
