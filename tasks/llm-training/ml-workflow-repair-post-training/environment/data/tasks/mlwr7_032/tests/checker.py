import json, os, stat
path = '/app/out/segments.json'
expected = {'run_1': 2, 'run_2': 3, 'run_3': 3, 'run_4': 8, 'run_5': 12}
try:
    parent = os.open('/app/out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open('segments.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 1024: raise ValueError('invalid file')
        raw = os.read(fd, 1025)
    finally:
        os.close(fd)
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d: raise ValueError('duplicate field')
            d[k] = v
        return d
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    ok = type(value) is dict and value.keys() == expected.keys() and all(type(value[k]) is int and value[k] == v for k,v in expected.items())
except (OSError, ValueError, UnicodeError, RecursionError, OverflowError):
    ok = False
if ok:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':1},f)
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'correct'},f)
else:
    print('Invalid or incorrect answer')
