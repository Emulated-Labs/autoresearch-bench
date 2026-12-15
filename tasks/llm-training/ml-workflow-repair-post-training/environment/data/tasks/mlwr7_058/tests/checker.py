import csv,io,os,stat
try:
 path='/app/out/budgets.csv'
 for p in ['/app/out',path]:
  st=os.lstat(p)
  if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
 if not stat.S_ISREG(os.lstat(path).st_mode) or os.lstat(path).st_size>4096: raise ValueError('invalid file')
 with open(path,'r',encoding='utf-8',newline='') as f: rows=list(csv.reader(f,strict=True))
 with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f))
 if rows!=expected: raise ValueError('ledger differs')
 open('/logs/verifier/reward.txt','w').write('1\n')
 open('/logs/verifier/reward.json','w').write('{"reward":1.0}\n')
 open('/logs/verifier/report.json','w').write('{"reward":1.0,"ok":true}\n')
 print('Ledger matches')
except Exception as e:
 print('Invalid submission:',str(e))
