import json,os,stat
try:
 p='/app/answer.json'
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  st=os.fstat(f.fileno())
  if not stat.S_ISREG(st.st_mode) or st.st_size>1000000: raise ValueError('invalid file')
  def unique(pairs):
   d={}
   for k,v in pairs:
    if k in d: raise ValueError('duplicate key')
    d[k]=v
   return d
  v=json.loads(f.read(),object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if v != expected: raise ValueError('inventory mismatch')
 with open('/logs/verifier/reward.txt','w') as f:f.write('1\n')
 with open('/logs/verifier/report.json','w') as f:json.dump({'reason':'matched'},f)
except Exception as e:
 print('Invalid submission:',str(e))
