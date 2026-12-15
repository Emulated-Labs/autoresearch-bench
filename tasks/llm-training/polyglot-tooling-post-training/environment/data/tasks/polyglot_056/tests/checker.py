import json, stat
from pathlib import Path
try:
 p=Path('/app/answer.json')
 st=p.lstat()
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('not a small regular file')
 def pairs(xs):
  d={}
  for k,v in xs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 with p.open('r',encoding='utf-8') as f:
  data=json.load(f,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if data != expected: raise ValueError('inventory differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"status":"correct"}\n')
except Exception as e:
 print('Invalid inventory:',str(e)[:300],flush=True)
