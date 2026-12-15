import os,json,stat
try:
 p='/app/answer.json'
 st=os.lstat(p)
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid answer file')
 with open(p,encoding='utf-8') as f:
  def pairs(kv):
   d={}
   for k,v in kv:
    if k in d: raise ValueError('duplicate key')
    d[k]=v
   return d
  answer=json.load(f,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid number')))
 with open('/tests/expected.json') as f: expected=json.load(f)
 ok=answer==expected
except Exception as e:
 print('Invalid answer:',e,flush=True); ok=False
with open('/logs/verifier/reward.txt','w') as f: f.write('1\n' if ok else '0\n')
with open('/logs/verifier/report.json','w') as f: json.dump({'correct':ok},f)
