import csv, json, os, stat
from pathlib import Path
log=Path(os.environ.get('LOG_DIR','/logs/verifier'))
reward=0
reason='incorrect or missing answer'
try:
 p=Path('/app/out/gate.csv')
 if p.parent.is_symlink(): raise ValueError('symlink directory')
 fd=os.open(p,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
 try:
  st=os.fstat(fd)
  if not stat.S_ISREG(st.st_mode) or st.st_size>65536: raise ValueError('invalid file type or size')
  with os.fdopen(fd,'r',encoding='utf-8',newline='') as f:
   fd=-1
   got=list(csv.reader(f,strict=True))
 finally:
  if fd>=0: os.close(fd)
 with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f))
 if got==expected: reward=1; reason='correct'
except (OSError,ValueError,UnicodeError,csv.Error,OverflowError) as e:
 reason=str(e)
report={'reward':reward,'failure_class':None if reward else 'invalid_submission','reason':reason}
(log/'report.json').write_text(json.dumps(report)+'\n')
(log/'reward.json').write_text(json.dumps({'reward':reward})+'\n')
(log/'reward.txt').write_text(str(reward)+'\n')
print(json.dumps(report))
