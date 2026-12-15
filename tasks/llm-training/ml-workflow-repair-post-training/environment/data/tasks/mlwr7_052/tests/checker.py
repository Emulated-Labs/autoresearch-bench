import os,stat,json,decimal
from pathlib import Path

def pairs(values):
 d={}
 for k,v in values:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d

def parse(path):
 return json.loads(path,parse_float=decimal.Decimal,parse_int=decimal.Decimal,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),object_pairs_hook=pairs)
try:
 for path in ['/app','/app/out']:
  if not stat.S_ISDIR(os.lstat(path).st_mode): raise ValueError('invalid directory')
 fd=os.open('/app/out/quota.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 try:
  st=os.fstat(fd)
  if not stat.S_ISREG(st.st_mode) or st.st_size>65536: raise ValueError('invalid file')
  with os.fdopen(fd,'rb') as f: data=f.read(65537)
 except BaseException:
  try: os.close(fd)
  except OSError: pass
  raise
 actual=parse(data.decode('utf-8'))
 expected=parse(Path('/tests/expected.json').read_text())
 if not isinstance(actual,dict) or set(actual)!=set(expected): raise ValueError('team keys')
 for team,v in actual.items():
  if not isinstance(v,dict) or set(v)!={'total_g','overrun_run','held_runs'}: raise ValueError('fields')
  if type(v['total_g']) is not decimal.Decimal or not v['total_g'].is_finite(): raise ValueError('total')
  if v!=expected[team]: raise ValueError('incorrect '+team)
 Path('/logs/verifier/reward.txt').write_text('1\n')
 Path('/logs/verifier/reward.json').write_text('{"reward": 1}\n')
 Path('/logs/verifier/report.json').write_text('{"status": "ok"}\n')
except Exception as e:
 print('Invalid submission:',str(e),flush=True)
