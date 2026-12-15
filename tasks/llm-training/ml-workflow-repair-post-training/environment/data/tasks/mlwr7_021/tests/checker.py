import json,os,stat
path='/app/out/alignment.json'
try:
 parent=os.lstat('/app/out')
 if not stat.S_ISDIR(parent.st_mode): raise ValueError('parent is not a directory')
 st=os.lstat(path)
 if not stat.S_ISREG(st.st_mode) or st.st_size>1000000: raise ValueError('not a regular, bounded file')
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: data=f.read(1000001)
 def unique(pairs):
  d={}
  for k,v in pairs:
   if k in d: raise ValueError('duplicate key')
   d[k]=v
  return d
 answer=json.loads(data,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid constant')))
 with open('/tests/expected.json') as f: expected=json.load(f)
 if answer != expected: raise ValueError('alignment differs')
except Exception as e:
 print('Invalid alignment:',str(e))
else:
 with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
 print('Alignment accepted')
