import json
import os
import stat

def pairs(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError('duplicate key')
        d[k] = v
    return d

try:
    directory = os.open('/app/out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open('report.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 1000000:
            raise ValueError('not a small regular file')
        with os.fdopen(fd, 'rb') as f:
            fd = -1
            raw = f.read(1000001)
        if len(raw) > 1000000:
            raise ValueError('too large')
    finally:
        if fd >= 0:
            os.close(fd)
    def reject_constant(x):
        raise ValueError('non-finite number')
    got = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    with open('/tests/expected.json') as f:
        expected = json.load(f)
    canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if canonical(got) != canonical(expected):
        raise ValueError('report differs from expected reconciliation')
except Exception as exc:
    print('Submission rejected:', str(exc)[:300], flush=True)
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'failure_class': 'submission_error', 'message': str(exc)[:300]}, f)
else:
    with open('/logs/verifier/reward.txt', 'w') as f:
        f.write('1\n')
    with open('/logs/verifier/reward.json', 'w') as f:
        json.dump({'reward': 1}, f)
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'message': 'Correct'}, f)
