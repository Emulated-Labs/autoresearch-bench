import json
import os
import stat


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError('duplicate key')
        obj[k] = v
    return obj


def read_submission():
    for p in ('/app', '/app/out'):
        s = os.lstat(p)
        if not stat.S_ISDIR(s.st_mode):
            raise ValueError('parent is not a directory')
    fd = os.open('/app/out/eval.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size > 65536:
            raise ValueError('invalid file')
        raw = f.read(65537)
    return json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

try:
    result = read_submission()
    with open('/tests/expected.json') as f:
        expected = json.load(f)
    if type(result) is not dict or set(result) != {'checkpoints', 'best_step'}:
        raise ValueError('invalid object')
    if type(result['best_step']) is not int or type(result['checkpoints']) is not list or len(result['checkpoints']) != len(expected['checkpoints']):
        raise ValueError('invalid fields')
    for item in result['checkpoints']:
        if type(item) is not dict or set(item) != {'step', 'accuracy', 'loss'} or type(item['step']) is not int or type(item['accuracy']) is not str or type(item['loss']) is not str:
            raise ValueError('invalid checkpoint')
    if result != expected:
        raise ValueError('metrics or selection differ')
    with open('/logs/verifier/reward.txt', 'w') as f:
        f.write('1\n')
    with open('/logs/verifier/reward.json', 'w') as f:
        json.dump({'reward': 1}, f)
    with open('/logs/verifier/report.json', 'w') as f:
        json.dump({'status': 'accepted'}, f)
except Exception as e:
    print('Submission rejected:', str(e)[:200], flush=True)
