import os, stat, hashlib, json
expected=json.load(open('/tests/expected.json'))
try:
 p='/app/out'
 if not stat.S_ISDIR(os.lstat(p).st_mode): raise ValueError('output path is not a directory')
 for name, digest in expected.items():
  path=p+'/'+name
  fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
  try:
   st=os.fstat(fd)
   if not stat.S_ISREG(st.st_mode) or st.st_size>4_000_000: raise ValueError(name+' is not a bounded regular file')
   with os.fdopen(fd,'rb',closefd=False) as f: data=f.read(4_000_001)
  finally: os.close(fd)
  if hashlib.sha256(data).hexdigest()!=digest: raise ValueError(name+' differs')
except (OSError,ValueError) as e:
 print('Invalid output:',e,flush=True)
else:
 with open('/logs/verifier/reward.txt','w') as f:f.write('1\n')
 with open('/logs/verifier/reward.json','w') as f:json.dump({'reward':1},f)
 with open('/logs/verifier/report.json','w') as f:json.dump({'status':'passed'},f)
