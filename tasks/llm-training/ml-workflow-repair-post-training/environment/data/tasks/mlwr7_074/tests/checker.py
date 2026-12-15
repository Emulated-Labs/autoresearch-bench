import json, os, stat

def pairs(items):
    d={}
    for k,v in items:
        if k in d: raise ValueError('duplicate key')
        d[k]=v
    return d

def read_answer():
    flags=os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    parent=os.open('/app',os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        out=os.open('out',os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,dir_fd=parent)
        try:
            fd=os.open('noise_audit.json',flags,dir_fd=out)
            try:
                st=os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size > 16384: raise ValueError('invalid file')
                data=os.read(fd,16385)
            finally: os.close(fd)
        finally: os.close(out)
    finally: os.close(parent)
    return json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))

try:
    result=read_answer()
    with open('/tests/expected.json') as f: expected=json.load(f)
    if type(result) is not dict or set(result)!=set(expected): raise ValueError('fields')
    if type(result['expected']) is not list or len(result['expected'])!=30 or any(type(x) is not str for x in result['expected']): raise ValueError('rates')
    bad=result['first_bad_epoch']
    if type(bad) is not dict or set(bad)!=set(expected['first_bad_epoch']) or any(type(x) is not int and x is not None for x in bad.values()): raise ValueError('epochs')
    if result != expected: raise ValueError('incorrect answer')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'accepted'},f)
    print('Accepted')
except Exception as e:
    print('Rejected:',type(e).__name__,str(e))
