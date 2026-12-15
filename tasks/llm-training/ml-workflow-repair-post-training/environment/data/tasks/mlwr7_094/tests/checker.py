import os, stat, json
expected=['output_norm.weight','blk.0.attn_v.weight']
reason='incorrect answer'
try:
 p='/app/bad_tensors.txt'; fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 try:
  st=os.fstat(fd)
  if not stat.S_ISREG(st.st_mode) or st.st_size>16384: raise ValueError('invalid file')
  data=os.read(fd,16385).decode('utf-8')
 finally: os.close(fd)
 answer='\n'.join(expected)
 if data == answer or data == answer+'\n':
  open('/logs/verifier/reward.txt','w').write('1\n'); reason='correct'
except (OSError,ValueError,UnicodeError) as e: reason=str(e)
print(reason)
with open('/logs/verifier/report.json','w') as f: json.dump({'result':reason},f)
