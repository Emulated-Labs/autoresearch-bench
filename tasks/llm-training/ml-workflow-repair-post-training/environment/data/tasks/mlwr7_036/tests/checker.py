import json, os, stat
from pathlib import Path

def obj(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError('duplicate field')
        d[k]=v
    return d

def parse(data):
    lines=data.decode('utf-8').splitlines()
    result=[]
    for line in lines:
        v=json.loads(line,object_pairs_hook=obj,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('constant')))
        if not isinstance(v,dict) or set(v)!={'page','column','line_index','text','bbox'}: raise ValueError('fields')
        if any(type(v[k]) is not int for k in ('page','column','line_index')): raise ValueError('integer')
        if type(v['text']) is not str or type(v['bbox']) is not list or len(v['bbox'])!=4 or any(type(x) is not int for x in v['bbox']): raise ValueError('types')
        result.append(v)
    return result

score=0
try:
    path='/app/out/lines.jsonl'
    for part in ('/app','/app/out',path):
        st=os.lstat(part)
        if stat.S_ISLNK(st.st_mode): raise ValueError('symlink')
    if not stat.S_ISREG(st.st_mode) or st.st_size>2000000: raise ValueError('file type or size')
    with open(path,'rb') as f: data=f.read(2000001)
    expected=Path('/tests/expected.jsonl').read_bytes()
    if parse(data)==parse(expected): score=1
    else: print('Output does not match the required records.')
except Exception as exc:
    print('Invalid or missing output:',str(exc)[:200])
Path('/logs/verifier/reward.txt').write_text(str(score)+'\n')
Path('/logs/verifier/report.json').write_text(json.dumps({'reward':score}))
