import os,stat,json
try:
 p='/app/answer.json'; s=os.lstat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>100000: raise ValueError('invalid file')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: raw=f.read(100001)
 def pairs(p):
  d={}
  for k,v in p:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 obj=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 ok=obj==json.load(open('/tests/expected.json'))
except Exception as e:
 print('Invalid answer:',str(e)); ok=False
if not ok: print('Answer does not match the resolved build list')
open('/logs/verifier/reward.txt','w').write('1\n' if ok else '0\n')
open('/logs/verifier/report.json','w').write(json.dumps({'correct':ok}))
