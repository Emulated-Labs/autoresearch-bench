import json, os, pathlib, stat

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d
try:
 path='/app/answer.json'
 st=os.lstat(path)
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('not a small regular file')
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: data=f.read(100001)
 result=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 expected=json.loads(pathlib.Path('/tests/expected.json').read_text())
 if result!=expected: raise ValueError('answer differs')
 pathlib.Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
 pathlib.Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
except Exception as e:
 print('Invalid answer:',str(e))
