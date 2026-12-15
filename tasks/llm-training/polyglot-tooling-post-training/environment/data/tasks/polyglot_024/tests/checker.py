import json, os, stat
try:
 fd=os.open('/app/answer.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 st=os.fstat(fd)
 if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
 def pairs(xs):
  d=dict(xs)
  if len(xs)!=len(d): raise ValueError('duplicate key')
  return d
 with os.fdopen(fd,'r',encoding='utf8') as f: answer=json.load(f,object_pairs_hook=pairs)
 with open('/tests/expected.json') as f: expected=json.load(f)
 ok=answer==expected
except Exception as e:
 print('Invalid answer:',e); ok=False
if not ok: print('Answer differs from the intended topology')
with open('/logs/verifier/reward.txt','w') as f: f.write('1' if ok else '0')
with open('/logs/verifier/report.json','w') as f: json.dump({'success':ok},f)
