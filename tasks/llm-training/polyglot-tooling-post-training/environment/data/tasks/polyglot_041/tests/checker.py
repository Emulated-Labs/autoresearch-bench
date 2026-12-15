import json
import os
import stat
from pathlib import Path

def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result

def read_json(data):
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

try:
    path = "/app/answer.json"
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_size > 1000000:
        raise ValueError("invalid answer file")
    with open(path, "rb") as f:
        actual = read_json(f.read())
    with open("/tests/expected.json", "rb") as f:
        expected = read_json(f.read())
    if not same(actual, expected):
        raise ValueError("answer differs")
    Path("/logs/verifier/reward.txt").write_text("1\n")
    Path("/logs/verifier/reward.json").write_text('{"reward":1}\n')
    Path("/logs/verifier/report.json").write_text('{"status":"ok"}\n')
except Exception as exc:
    print("Invalid answer:", exc)
