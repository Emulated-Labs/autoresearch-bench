import json, os, stat

def unique(pairs):
    result = {}
    for key, val in pairs:
        if key in result: raise ValueError('duplicate key')
        result[key] = val
    return result

try:
    d = os.open('/app/out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        f = os.open('collapse.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=d)
        try:
            info = os.fstat(f)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 4096: raise ValueError('invalid file')
            raw = os.read(f, 4097)
        finally: os.close(f)
    finally: os.close(d)
    answer = json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    with open('/tests/expected.json') as f: expected = json.load(f)
    if not isinstance(answer, dict) or set(answer) != set(expected): raise ValueError('run names')
    for name, value in answer.items():
        if not isinstance(value, dict) or set(value) != {'onset','effective_rank'}: raise ValueError('fields')
        if value['onset'] is not None and type(value['onset']) is not int: raise ValueError('onset type')
        if value['effective_rank'] is not None and type(value['effective_rank']) is not str: raise ValueError('rank type')
        if value != expected[name]: raise ValueError('incorrect result for '+name)
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'status':'ok'},f)
except Exception as e:
    print('Invalid submission:', str(e), flush=True)
