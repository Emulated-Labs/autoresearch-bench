import json, os, stat
path='/app/answer.json'
try:
 s=os.lstat(path)
 if not stat.S_ISREG(s.st_mode) or s.st_size > 100000: raise ValueError('invalid file')
 with open(path,'rb') as f: data=f.read(100001)
 def unique(pairs):
  d={}
  for k,v in pairs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 actual=json.loads(data,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json') as f: expected=json.load(f)
 ok=actual==expected
except Exception as e:
 print('Invalid answer:',str(e)[:200]); ok=False
if not ok: print('Answer does not match the release plan')
with open('/logs/verifier/reward.txt','w') as f: f.write('1\n' if ok else '0\n')
with open('/logs/verifier/report.json','w') as f: json.dump({'correct':ok},f)
