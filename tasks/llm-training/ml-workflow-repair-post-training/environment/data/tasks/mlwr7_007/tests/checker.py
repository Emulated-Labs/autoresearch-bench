import csv,io,os,stat
try:
 p='/app/out/runs_resolved.csv'
 s=os.lstat(p)
 if not stat.S_ISREG(s.st_mode) or s.st_size>16384: raise ValueError('invalid file type or size')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f: got=f.read(16385)
 if not got.endswith(b'\n'): raise ValueError('missing final newline')
 rows=list(csv.reader(io.StringIO(got.decode('utf-8'),newline=''),strict=True))
 with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f,strict=True))
 if rows!=expected: raise ValueError('output differs from expected rows')
 with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
 with open('/logs/verifier/reward.json','w') as f: f.write('{"reward":1}\n')
 with open('/logs/verifier/report.json','w') as f: f.write('{"status":"passed"}\n')
 print('All rows match')
except (OSError,ValueError,UnicodeError,csv.Error) as e:
 print('Rejected:',e)
