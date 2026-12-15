import json, os, stat

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d
try:
 p='/app/answer.json'
 s=os.lstat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>1000000 or s.st_nlink != 1: raise ValueError('invalid file')
 with open(p, encoding='utf8') as f: actual=json.load(f, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 with open('/tests/expected.json') as f: expected=json.load(f)
 ok=actual==expected
except Exception as e:
 print('Invalid answer:',e,flush=True); ok=False
if not ok: print('Answer does not match dependency inventory',flush=True)
with open('/logs/verifier/reward.txt','w') as f: f.write('1' if ok else '0')
with open('/logs/verifier/report.json','w') as f: json.dump({'success':ok},f)
