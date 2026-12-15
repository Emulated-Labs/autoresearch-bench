import csv,io,json,os,stat
path='/app/out/outcomes.csv'
reason='invalid submission'
try:
    for p in ['/app','/app/out',path]:
        st=os.lstat(p)
        if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(st.st_mode) or st.st_size>200000: raise ValueError('not a small regular file')
    with open(path,'rb') as f: data=f.read(200001)
    rows=list(csv.reader(io.StringIO(data.decode('utf-8'),newline=''),strict=True))
    with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f,strict=True))
    if rows!=expected: raise ValueError('rows differ')
    reason='match'
    with open('/logs/verifier/reward.txt','w') as f:f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f:json.dump({'reward':1},f)
except Exception as e:
    reason=str(e)
print(reason,flush=True)
with open('/logs/verifier/report.json','w') as f:json.dump({'reason':reason},f)
