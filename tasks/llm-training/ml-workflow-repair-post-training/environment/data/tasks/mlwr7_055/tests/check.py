import os, stat
from pathlib import Path
try:
 p='/app/drop_ids.txt'
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 try:
  st=os.fstat(fd)
  if not stat.S_ISREG(st.st_mode) or st.st_size>262144: raise ValueError('not a regular bounded file')
  with os.fdopen(fd,'rb') as f:
   fd=-1
   data=f.read(262145)
 finally:
  if fd>=0: os.close(fd)
 expected=Path('/tests/expected.txt').read_bytes()
 if data != expected: raise ValueError('incorrect IDs or format')
 Path('/logs/verifier/report.json').write_text('{}\n')
 Path('/logs/verifier/reward.txt').write_text('1\n')
 print('Correct ordered IDs')
except (OSError, ValueError) as e:
 print('Rejected:',e)
