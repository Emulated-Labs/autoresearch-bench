import json, os, stat
from pathlib import Path

def pairs(p):
 d={}
 for k,v in p:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d

def parse(data):
 return [json.loads(line, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant'))) for line in data.splitlines()]

def same(a,b):
 if type(a) is not type(b): return False
 if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
 if isinstance(a,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
 return a==b
try:
 path='/app/out/params.jsonl'
 for p in ['/app/out',path]:
  s=os.lstat(p)
  if stat.S_ISLNK(s.st_mode): raise ValueError('symlink')
 if not stat.S_ISREG(s.st_mode) or s.st_size>200000: raise ValueError('invalid file')
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: data=f.read(200001)
 if len(data)>200000: raise ValueError('too large')
 actual=parse(data.decode('utf-8'))
 expected=parse(Path('/tests/expected.jsonl').read_text())
 if not same(actual,expected): raise ValueError('results differ')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
except Exception as e:
 print('Submission rejected:',str(e),flush=True)
