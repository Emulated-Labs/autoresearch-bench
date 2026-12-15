import json, os, stat

def reject_duplicates(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key')
  d[k]=v
 return d

def main():
 p='/app/out/graph.json'
 try:
  for path in ['/app','/app/out',p]:
   st=os.lstat(path)
   if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
  if not stat.S_ISREG(st.st_mode) or st.st_size>10000000: raise ValueError('file type or size')
  fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
  with os.fdopen(fd,'r',encoding='utf8') as f:
   obj=json.load(f,object_pairs_hook=reject_duplicates,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('constant')))
  with open('/tests/expected.json',encoding='utf8') as f: expected=json.load(f)
  def same(a,b):
   if type(a) is not type(b): return False
   if isinstance(b,dict): return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
   if isinstance(b,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
   return a==b
  if not same(obj,expected): raise ValueError('graph differs')
 except Exception as e:
  print('Invalid graph:',str(e)[:200],flush=True)
  return
 with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
 with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
 with open('/logs/verifier/report.json','w') as f: json.dump({'status':'pass'},f)
 print('Graph accepted',flush=True)
main()
