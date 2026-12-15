import csv, io, json, os, stat
from pathlib import Path
log=Path('/logs/verifier')
def put(name, data):
    path=log/name
    try:
        if path.is_dir() and not path.is_symlink():
            import shutil
            shutil.rmtree(path)
        else: path.unlink(missing_ok=True)
    except OSError: pass
    path.write_text(data)
put('reward.json',json.dumps({'reward':0}))
put('reward.txt','0\n')
put('report.json', json.dumps({'result':'incorrect submission'}))
try:
    directory=os.open('/app/out',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fd=os.open('jobs.csv',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
        try:
            st=os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size>100000: raise ValueError('invalid file')
            with os.fdopen(fd,'rb',closefd=False) as f: data=f.read(100001)
        finally: os.close(fd)
    finally: os.close(directory)
    if len(data)>100000: raise ValueError('oversize')
    rows=list(csv.reader(io.StringIO(data.decode('utf-8'),newline=''),strict=True))
    with open('/tests/expected.csv',newline='') as f: expected=list(csv.reader(f))
    if rows!=expected: raise ValueError('rows differ from replay')
    put('reward.json',json.dumps({'reward':1}))
    put('reward.txt','1\n')
    put('report.json',json.dumps({'result':'correct'}))
except Exception as e:
    print('Rejected:',type(e).__name__,str(e),flush=True)
