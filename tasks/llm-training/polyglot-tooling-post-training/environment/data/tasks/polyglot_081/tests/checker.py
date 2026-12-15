import json, os, shutil, stat, sys

ANSWER = "/app/answer.json"
EXPECTED = "/tests/expected.json"
LOGS = "/logs/verifier"
MAX_BYTES = 2_000_000


def clear(path):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
        shutil.rmtree(path, ignore_errors=True)
    else:
        os.unlink(path)


def write_result(reward, report):
    os.makedirs(LOGS, exist_ok=True)
    for name, text in (("reward.txt", f"{reward}\n"), ("reward.json", json.dumps({"reward": reward}) + "\n"),
                       ("report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")):
        p = os.path.join(LOGS, name)
        clear(p)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(text)


def reject_const(c):
    raise ValueError("non-finite number")


def load_answer():
    st = os.lstat(ANSWER)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("answer is not a regular file")
    if st.st_size > MAX_BYTES:
        raise ValueError("answer too large")
    with open(ANSWER, "rb") as f:
        raw = f.read(MAX_BYTES + 1)
    return json.loads(raw.decode("utf-8"), parse_constant=reject_const)


def main():
    write_result(0, {"reward": 0, "failed_check": "not_graded"})
    report = {"reward": 0}
    try:
        for p in (ANSWER, os.path.dirname(ANSWER)):
            if os.path.islink(p):
                raise ValueError("symlink in answer path")
        got = load_answer()
        if not isinstance(got, dict):
            raise ValueError("answer is not an object")
    except (OSError, ValueError, RecursionError, UnicodeDecodeError) as e:
        report.update(failed_check="answer_invalid", failure_class="submission_fault", detail=str(e)[:200])
        print("answer rejected:", report["detail"])
        write_result(0, report)
        return
    want = json.load(open(EXPECTED))
    def canon(v):
        return json.dumps(v, sort_keys=True)
    try:
        bad = sorted(k for k in set(want) | set(got) if k not in got or k not in want or canon(got[k]) != canon(want[k]))
    except (RecursionError, ValueError):
        bad = ["answer"]
    if bad:
        report.update(failed_check="mismatch", failure_class="submission_fault", sections=bad)
        print("sections that differ:", ", ".join(bad))
        write_result(0, report)
        return
    print("all sections match")
    write_result(1, {"reward": 1})


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # keep the 0 already written
        print("grader error:", type(e).__name__)
        raise SystemExit(0)
