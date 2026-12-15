import json, os, stat

def pairs(p):
    d={}
    for k,v in p:
        if k in d: raise ValueError('duplicate field')
        d[k]=v
    return d

def parse(data):
    rows=[]
    for line in data.decode('utf-8').splitlines():
        if not line: raise ValueError('empty line')
        row=json.loads(line, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if type(row) is not dict or set(row) != {'qid','ids'} or type(row['qid']) is not str or type(row['ids']) is not list or any(type(x) is not int for x in row['ids']):
            raise ValueError('invalid row')
        rows.append(row)
    return rows

try:
    for p in ('/app','/app/out','/app/out/results.jsonl'):
        st=os.lstat(p)
        if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
    with open('/app/out/results.jsonl','rb') as f: data=f.read(100001)
    actual=parse(data)
    with open('/tests/expected.jsonl','rb') as f: expected=parse(f.read())
    if actual != expected: raise ValueError('results differ')
    score=1
    reason='all results match'
except Exception as exc:
    score=0
    reason=str(exc)
print(reason, flush=True)
with open('/logs/verifier/report.json','w') as f: json.dump({'reason':reason},f)
with open('/logs/verifier/reward.txt','w') as f: f.write(str(score)+'\n')
