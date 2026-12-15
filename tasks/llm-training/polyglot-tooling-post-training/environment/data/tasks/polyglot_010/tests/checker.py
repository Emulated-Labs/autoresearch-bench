import json, os, stat

def pairs(items):
    result={}
    for k,v in items:
        if k in result: raise ValueError('duplicate key')
        result[k]=v
    return result

def reject_constant(x): raise ValueError('non-finite number')
try:
    fd=os.open('/app/answer.json',os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 200000: raise ValueError('invalid file')
        data=os.read(fd,200001)
    finally: os.close(fd)
    answer=json.loads(data,object_pairs_hook=pairs,parse_constant=reject_constant)
    expected=json.load(open('/tests/expected.json'))
    if answer != expected: raise ValueError('answer differs from plan')
except Exception as e:
    print('Invalid answer:',str(e))
else:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'correct'},f)
