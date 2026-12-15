"""Judge: reads /app/answer.json as untrusted data and compares it exactly with the expected answer."""
import json
import os
import shutil
import stat
import sys

ANSWER = "/app/answer.json"
LOG = os.environ.get("LOG_DIR", "/logs/verifier")
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 1 << 20


def write(reward, reason, fields):
    for name in ("reward.json", "reward.txt", "report.json"):
        p = os.path.join(LOG, name)
        if os.path.islink(p) or os.path.isfile(p):
            os.unlink(p)
        elif os.path.isdir(p):
            shutil.rmtree(p)
    with open(os.path.join(LOG, "reward.json"), "w") as f:
        json.dump({"reward": float(reward)}, f)
    with open(os.path.join(LOG, "report.json"), "w") as f:
        json.dump({"reward": float(reward), "reason": reason, "fields": fields}, f, indent=1)
    print(f"reward={reward} reason={reason}")
    for k, v in fields.items():
        print(f"  {k}: {v}")


def load(path):
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("answer is not a regular file")
    if st.st_size > MAX_BYTES:
        raise ValueError("answer too large")
    raw = open(path, "rb").read()

    def no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("duplicate key")
            d[k] = v
        return d

    def bad(c):
        raise ValueError("non-finite number")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=no_dups, parse_constant=bad)


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    try:
        os.makedirs(LOG, exist_ok=True)
    except OSError:
        pass
    expected = json.load(open(os.path.join(HERE, "expected.json")))
    try:
        got = load(ANSWER)
    except Exception as e:  # unreadable or malformed answer: the submission's fault
        write(0, f"invalid_submission: {type(e).__name__}: {e}", {})
        return
    if not isinstance(got, dict):
        write(0, "invalid_submission: top level is not an object", {})
        return
    fields = {k: ("ok" if k in got and same(got[k], expected[k]) else "wrong") for k in expected}
    extra = sorted(set(got) - set(expected))
    if extra:
        fields["unexpected_keys"] = ",".join(map(str, extra))
    ok = all(v == "ok" for v in fields.values())
    write(1 if ok else 0, "match" if ok else "mismatch", fields)


try:
    main()
except BaseException as e:  # never leave without a reward file
    try:
        write(0, f"judge_error: {type(e).__name__}", {})
    except Exception:
        pass
    sys.exit(0)
