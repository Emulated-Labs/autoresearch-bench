import json, os, stat
path='/app/out/normalized.jsonl'
def pairs(xs):
    d={}
    for k,v in xs:
        if k in d: raise ValueError('duplicate field')
        d[k]=v
    return d
try:
    if not stat.S_ISDIR(os.lstat('/app/out').st_mode): raise ValueError('output directory is not a directory')
    fd=os.open(path,os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 2000000: raise ValueError('invalid file type or size')
        with os.fdopen(fd,'rb',closefd=False) as f: raw=f.read(2000001)
    finally: os.close(fd)
    lines=raw.decode('utf-8').split('\n')
    if lines[-1] == '': lines.pop()
    with open('/tests/expected.jsonl',encoding='utf8') as f: expected=[json.loads(x) for x in f]
    if len(lines)!=len(expected): raise ValueError('wrong record count')
    for i,(line,want) in enumerate(zip(lines,expected),1):
        got=json.loads(line,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
        if not isinstance(got,dict) or set(got)!={'id','text'} or got!=want: raise ValueError('mismatch at record '+str(i))
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'reason':'match'},f)
except Exception as e:
    print('Rejected:',str(e),flush=True)
    with open('/logs/verifier/report.json','w') as f: json.dump({'reason':str(e)},f)
