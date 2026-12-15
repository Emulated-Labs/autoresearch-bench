import os, stat, csv, io, json, re
p='/app/out/ovms_replay.csv'
try:
    for path in ('/app','/app/out',p):
        st=os.lstat(path)
        if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(st.st_mode) or st.st_size>4096: raise ValueError('invalid file')
    with open(p,'rb') as f: raw=f.read(4097)
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8'),newline=''),strict=True))
    with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f))
    ok=(len(rows)==len(expected) and rows[0]==expected[0])
    if ok:
        for row, target in zip(rows[1:], expected[1:]):
            if len(row)!=4 or row[0]!=target[0] or any(not re.fullmatch(r"[0-9]+", v) or int(v)!=int(t) for v,t in zip(row[1:], target[1:])):
                ok=False; break
    if not ok: print('CSV contents differ from required replay')
except Exception as e:
    print('Invalid submission:', str(e))
    ok=False
if ok:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
with open('/logs/verifier/report.json','w') as f: json.dump({'result':'correct' if ok else 'incorrect'},f)
