import os,stat,json
result=0
reason='invalid submission'
try:
 p='/app/out/theil.json'
 for parent in ('/app', '/app/out'):
  if not stat.S_ISDIR(os.lstat(parent).st_mode): raise ValueError('invalid parent')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 s=os.fstat(fd)
 if not stat.S_ISREG(s.st_mode) or s.st_size>16384: raise ValueError('invalid file')
 with os.fdopen(fd,'rb') as f: data=f.read(16385)
 def pairs(items):
  d={}
  for k,v in items:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 actual=json.loads(data,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if actual==expected: result=1;reason='correct'
 else: reason='output does not match'
except Exception as e: reason=str(e)
print(reason)
with open('/logs/verifier/reward.txt','w') as f:f.write(str(result)+'\n')
with open('/logs/verifier/report.json','w') as f:json.dump({'reason':reason},f)
