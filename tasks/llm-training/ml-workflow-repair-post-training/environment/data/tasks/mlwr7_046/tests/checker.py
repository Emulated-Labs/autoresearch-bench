import os, stat
from pathlib import Path

def read_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 65536 or st.st_nlink != 1:
            raise ValueError('invalid file')
        return os.read(fd, 65537)
    finally:
        os.close(fd)

try:
    p = Path('/app/out')
    s = os.lstat(p)
    if not stat.S_ISDIR(s.st_mode):
        raise ValueError('invalid directory')
    for name, expected in [('run_costs.csv','run_expected.csv'),('team_costs.csv','team_expected.csv')]:
        if read_regular(p / name) != Path('/tests',expected).read_bytes():
            raise ValueError('incorrect '+name)
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"correct"}\n')
except (OSError, ValueError) as e:
    print('Invalid submission:', e, flush=True)
