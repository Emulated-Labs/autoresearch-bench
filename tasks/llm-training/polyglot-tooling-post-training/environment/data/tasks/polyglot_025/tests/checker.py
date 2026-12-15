import json, os, stat
from pathlib import Path
p='/app/answer.json'
try:
 st=os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size > 65536: raise ValueError('invalid file')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: raw=f.read(65537)
 def unique(pairs):
  d={}
  for k,v in pairs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 answer=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if answer != expected: raise ValueError('incorrect graph')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/report.json').write_text('{"result":"ok"}\n')
except Exception as e:
 print('Answer rejected:',str(e)[:200],flush=True)
