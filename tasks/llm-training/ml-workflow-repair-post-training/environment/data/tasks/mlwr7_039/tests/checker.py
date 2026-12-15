import csv, json, os, stat
from pathlib import Path

def read(path):
 st=os.lstat(path)
 if not stat.S_ISREG(st.st_mode) or st.st_size > 65536: raise ValueError('invalid file')
 fd=os.open(path,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: return f.read(65537).decode('utf-8')
try:
 p=Path('/app/out')
 if not stat.S_ISDIR(os.lstat(p).st_mode): raise ValueError('invalid directory')
 actual=list(csv.reader(read(p/'brackets.csv').splitlines(),strict=True))
 expected=list(csv.reader(Path('/tests/expected.csv').read_text().splitlines(),strict=True))
 if actual!=expected: raise ValueError('bracket rows differ')
 def pairs(x):
  d={}
  for k,v in x:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 got=json.loads(read(p/'incumbent.json'),object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
 expected_json=json.loads(Path('/tests/expected.json').read_text())
 if type(got)!=dict or set(got)!=set(expected_json) or any(type(got[k])!=type(v) for k,v in expected_json.items()) or got!=expected_json: raise ValueError('incumbent differs')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
except Exception as e:
 print('Invalid submission:',str(e),flush=True)
