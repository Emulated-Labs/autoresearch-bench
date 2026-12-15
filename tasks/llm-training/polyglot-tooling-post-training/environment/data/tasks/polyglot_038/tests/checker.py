import json, os, stat
score=0
try:
 fd=os.open('/app/answer.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 s=os.fstat(fd)
 if not stat.S_ISREG(s.st_mode) or s.st_size>1000000: raise ValueError('invalid file')
 with os.fdopen(fd,'rb') as f: raw=f.read(1000001)
 def unique(pairs):
  d={}
  for k,v in pairs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 answer=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if answer==expected: score=1
 else: print('Answer differs from required provenance inventory')
except Exception as e: print('Invalid answer:',str(e)[:300])
with open('/logs/verifier/reward.txt','w') as f: f.write(str(score)+'\n')
with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':score},f)
with open('/logs/verifier/report.json','w') as f: json.dump({'score':score},f)
