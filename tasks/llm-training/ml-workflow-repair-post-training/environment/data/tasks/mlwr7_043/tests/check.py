import hashlib, json, os, stat
try:
    directory = os.open('/app/out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open('ledger.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 4096:
            raise ValueError('invalid file')
        data = os.read(fd, 4097)
    finally:
        os.close(fd)
    answer = json.loads(data.decode('utf-8'))
    if type(answer) is not list or len(answer) != 4 or any(type(x) is not str for x in answer):
        raise ValueError('invalid array')
    canonical = json.dumps(answer, separators=(',', ':')).encode('utf-8')
    expected = open('/tests/expected.sha256').read().strip()
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise ValueError('ledger differs')
except Exception as exc:
    print('Ledger rejected:', str(exc))
else:
    open('/logs/verifier/reward.txt', 'w').write('1\n')
    open('/logs/verifier/report.json', 'w').write('{"ok":true}\n')
