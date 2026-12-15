import json
import os
import stat

LOG = '/logs/verifier'


def write_report(valid, failure_class, reason):
    with open(os.path.join(LOG, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump({'valid': valid, 'failure_class': failure_class, 'reason': reason}, f)
        f.write('\n')


def pairs(values):
    out = {}
    for key, value in values:
        if key in out:
            raise ValueError('duplicate key')
        out[key] = value
    return out


def load_answer():
    path = '/app/answer.json'
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 1000000:
            raise ValueError('answer must be a small regular file')
        data = f.read(1000001)
    if len(data) > 1000000:
        raise ValueError('answer is too large')
    def reject_constant(value):
        raise ValueError('invalid number')
    return json.loads(data.decode('utf-8'), object_pairs_hook=pairs,
                      parse_constant=reject_constant)


def main():
    try:
        with open('/tests/expected.json', 'r', encoding='utf-8') as f:
            expected = json.load(f)
    except Exception as exc:
        write_report(False, 'grader_failure', 'cannot read expected graph')
        print('Verifier failed to read expected graph:', exc)
        return
    try:
        answer = load_answer()
        if answer != expected:
            raise ValueError('answer does not match the resolved graph')
    except (OSError, ValueError, UnicodeError, RecursionError, OverflowError) as exc:
        write_report(False, 'invalid_submission', str(exc))
        print('Answer rejected:', exc)
        return
    write_report(True, None, None)
    with open(os.path.join(LOG, 'reward.txt'), 'w', encoding='utf-8') as f:
        f.write('1\n')
    print('Answer accepted')


if __name__ == '__main__':
    main()
