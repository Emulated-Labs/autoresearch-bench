import json,os,stat
from pathlib import Path

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d
try:
 p='/app/answer.json'
 s=os.lstat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>16384: raise ValueError('invalid file')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: data=f.read(16385)
 result=json.loads(data,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(Path('/tests/expected.json').read_text())
 if result!=expected: raise ValueError('inventory differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/report.json').write_text(json.dumps({'result':'correct'}))
except Exception as e:
 print('Rejected:',str(e))
 Path('/logs/verifier/report.json').write_text(json.dumps({'result':'incorrect','reason':str(e)}))
