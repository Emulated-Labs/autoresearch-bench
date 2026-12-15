import os,stat,csv,io,json
try:
    directory=os.open('/app/out',os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd=os.open('resolved.csv',os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd,'rb') as f:
        s=os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size>100000:
            raise ValueError('not a small regular file')
        data=f.read(100001)
    rows=list(csv.reader(io.StringIO(data.decode('utf-8'), newline=''),strict=True))
    with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f))
    if rows != expected: raise ValueError('content differs')
except (OSError,ValueError,UnicodeError,csv.Error) as e:
    print('Invalid result:',e)
    with open('/logs/verifier/report.json','w') as f: json.dump({'reason':str(e)},f)
else:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'result':'ok'},f)
    print('Result matches.')
