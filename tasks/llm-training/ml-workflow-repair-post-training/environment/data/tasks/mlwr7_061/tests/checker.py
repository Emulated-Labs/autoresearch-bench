import json, os, stat

def no_duplicates(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate field')
  d[k]=v
 return d

def same(a,b):
 if type(a) is not type(b): return False
 if isinstance(b,dict): return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
 if isinstance(b,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
 return a==b

try:
 for p in ('/app','/app/out'):
  if not stat.S_ISDIR(os.lstat(p).st_mode): raise ValueError('invalid parent')
 fd=os.open('/app/out/resume.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  st=os.fstat(f.fileno())
  if not stat.S_ISREG(st.st_mode) or st.st_size>65536: raise ValueError('invalid file')
  data=f.read(65537)
 result=json.loads(data.decode('utf-8'),object_pairs_hook=no_duplicates,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('non-finite')))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if not same(result,expected): raise ValueError('answer differs')
 with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
 with open('/logs/verifier/report.json','w') as f: json.dump({'status':'correct'},f)
 print('Correct')
except Exception as e:
 print('Rejected:',type(e).__name__,str(e)[:200])
