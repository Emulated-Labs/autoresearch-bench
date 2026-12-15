import os, stat
try:
    p='/app/answer.txt'
    st=os.lstat(p)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 64: raise ValueError('invalid file')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f: data=f.read(65)
    expected=open('/tests/expected.txt','rb').read()
    if data != expected: raise ValueError('answer mismatch')
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: f.write('{"reward": 1}\n')
    with open('/logs/verifier/report.json','w') as f: f.write('{"status":"correct"}\n')
except Exception as e:
    print('Incorrect:',e)
