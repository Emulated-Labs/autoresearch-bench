import os, stat, json
from pathlib import Path

def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('duplicate field')
        result[key] = value
    return result

def read_submission():
    if not stat.S_ISDIR(os.lstat('/app/out').st_mode): raise ValueError('not a directory')
    fd = os.open('/app/out/result.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 100000: raise ValueError('invalid file')
        data = os.read(fd, 100001).decode('utf-8')
    finally:
        os.close(fd)
    return json.loads(data, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('invalid number')))
try:
    actual = read_submission()
    expected = json.loads(Path('/tests/expected.json').read_text())
    if not isinstance(actual, dict) or set(actual) != {'partitions', 'quarantine'}: raise ValueError('invalid fields')
    if not isinstance(actual['partitions'], list) or any(not isinstance(row, list) or len(row) != 4 or any(type(x) is not str for x in row[:3]) or type(row[3]) is not int for row in actual['partitions']): raise ValueError('invalid partition')
    if not isinstance(actual['quarantine'], list) or any(type(x) is not str for x in actual['quarantine']): raise ValueError('invalid quarantine')
    if actual != expected: raise ValueError('result differs')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"ok"}\n')
    print('All partitions and quarantine paths match.')
except Exception as e:
    print('Submission rejected:', str(e), flush=True)
