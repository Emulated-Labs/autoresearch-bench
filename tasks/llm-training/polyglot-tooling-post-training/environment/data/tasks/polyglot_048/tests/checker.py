import json, os, stat
score=0
try:
 p='/app/answer.json'
 st=os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
 def pairs(items):
  d={}
  for k,v in items:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 with open(p,encoding='utf-8') as f: answer=json.load(f, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json',encoding='utf-8') as f: expected=json.load(f)
 if json.dumps(answer, sort_keys=True) == json.dumps(expected, sort_keys=True): score=1
except Exception as e:
 print('Invalid answer:',e)
open('/logs/verifier/reward.txt','w').write(str(score)+'\n')
open('/logs/verifier/report.json','w').write(json.dumps({'score':score}))
