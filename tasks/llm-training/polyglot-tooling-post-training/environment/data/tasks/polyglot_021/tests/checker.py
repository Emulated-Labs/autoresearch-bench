import json, os, stat
try:
 p='/app/answer.json'; st=os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
 def pairs(items):
  d={}
  for k,v in items:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 with open(p,encoding='utf-8') as f: actual=json.load(f,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if actual != expected: raise ValueError('answer differs')
 for name,value in [('reward.txt','1\n'),('reward.json','{"reward":1}\n'),('report.json','{"status":"accepted"}\n')]:
  with open('/logs/verifier/'+name,'w') as f:f.write(value)
except Exception as e:
 print('Rejected:',str(e))
