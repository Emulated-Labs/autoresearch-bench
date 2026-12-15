import json, os, stat
try:
 p='/app/out/dduf_report.json'
 for q in ['/app/out',p]:
  s=os.lstat(q)
  if stat.S_ISLNK(s.st_mode): raise ValueError('symlink')
 s=os.stat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>100000: raise ValueError('bad file')
 def pairs(xs):
  d={}
  for k,v in xs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 with open(p,encoding='utf-8') as f: actual=json.load(f,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
 with open('/tests/expected.json') as f: expected=json.load(f)
 def same(a,b):
  if type(a) is not type(b): return False
  if isinstance(b,dict): return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
  if isinstance(b,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
  return a==b
 if not same(actual,expected): raise ValueError('report differs')
 open('/logs/verifier/reward.txt','w').write('1\n')
 open('/logs/verifier/report.json','w').write('{"status":"ok"}\n')
except Exception as e:
 print('Invalid submission:',str(e)[:200],flush=True)
