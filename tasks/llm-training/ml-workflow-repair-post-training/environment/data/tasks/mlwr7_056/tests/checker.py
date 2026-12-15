import json
import os
import stat
from pathlib import Path

try:
    root = os.open('/app', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        directory = os.open('out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            fd = os.open('classes.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size > 10000:
                    raise ValueError('invalid file')
                with os.fdopen(fd, 'rb', closefd=False) as f:
                    data = f.read(10001)
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    finally:
        os.close(root)
    actual = json.loads(data, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    expected = json.loads(Path('/tests/expected.json').read_text())
    if actual != expected:
        raise ValueError('classes mismatch')
    print('Vocabularies recovered')
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"reason":"complete"}\n')
except Exception as exc:
    print('Recovery incomplete:', str(exc), flush=True)
    Path('/logs/verifier/report.json').write_text('{"reason":"invalid or incomplete submission"}\n')
