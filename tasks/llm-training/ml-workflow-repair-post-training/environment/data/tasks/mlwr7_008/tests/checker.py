import json, os, stat
from pathlib import Path

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d

try:
 path='/app/out/dcal.json'
 for p in ['/app','/app/out']:
  if not stat.S_ISDIR(os.lstat(p).st_mode): raise ValueError('invalid directory')
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  s=os.fstat(f.fileno())
  if not stat.S_ISREG(s.st_mode) or s.st_size>10000: raise ValueError('invalid file')
  raw=f.read(10001)
 obj=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if obj!=expected: raise ValueError('answer differs')
 for name in expected:
  if type(obj[name]['pass']) is not bool: raise ValueError('invalid boolean')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"success":true}\n')
 print('Answer accepted')
except Exception as e:
 print('Answer rejected:',str(e)[:200])
 Path('/logs/verifier/report.json').write_text(json.dumps({'failure_class':'submission','reason':str(e)[:200]}))
