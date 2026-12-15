import json, os, stat
try:
 p='/app/answer.json'
 s=os.lstat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>65536: raise ValueError('invalid file')
 with open(p,'rb') as f: data=f.read(65537)
 def pairs(ps):
  d={}
  for k,v in ps:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 answer=json.loads(data,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 expected=json.load(open('/tests/expected.json'))
 if answer != expected: raise ValueError('inventory differs')
 with open('/logs/verifier/reward.txt','w') as f:f.write('1\n')
 with open('/logs/verifier/reward.json','w') as f:json.dump({'reward':1},f)
 with open('/logs/verifier/report.json','w') as f:json.dump({'status':'ok'},f)
except Exception as e:
 print('Invalid inventory:',str(e),flush=True)
