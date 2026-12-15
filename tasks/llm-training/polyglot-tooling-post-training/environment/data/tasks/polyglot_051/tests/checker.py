import json, os, stat

def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate field')
  d[k]=v
 return d
try:
 fd=os.open('/app/answer.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 try:
  s=os.fstat(fd)
  if not stat.S_ISREG(s.st_mode) or s.st_size>65536: raise ValueError('invalid file')
  data=os.read(fd,65537)
 finally: os.close(fd)
 actual=json.loads(data.decode('utf-8'),object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
 expected=json.load(open('/tests/expected.json'))
 ok=actual==expected
 if not ok: print('Inventory does not match the release')
except Exception as e:
 print('Invalid inventory:',str(e)); ok=False
if ok:
 with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
with open('/logs/verifier/report.json','w') as f: json.dump({'reward':int(ok)},f)
