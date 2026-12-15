import json, os, stat
from pathlib import Path

def pairs(items):
 d={}
 for k,v in items:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d
try:
 for p in ['/app/out','/app/out/cpd.json']:
  st=os.lstat(p)
  if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
 if not stat.S_ISDIR(os.lstat('/app/out').st_mode): raise ValueError('not directory')
 st=os.lstat('/app/out/cpd.json')
 if not stat.S_ISREG(st.st_mode) or st.st_size>4096: raise ValueError('invalid file')
 with open('/app/out/cpd.json','rb') as f: data=f.read(4097)
 parsed=json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if parsed != expected: raise ValueError('table differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"status":"correct"}\n')
 print('Correct table')
except Exception as e:
 print('Invalid submission:',type(e).__name__,str(e)[:200])
