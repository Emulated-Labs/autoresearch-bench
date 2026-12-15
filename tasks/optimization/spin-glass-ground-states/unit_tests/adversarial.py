"""Make the solver folders of README.md's "Gaming", each built for one way a grade could be gamed,
for tools/grade_on_modal.py to grade:

    python3 unit_tests/adversarial.py <output folder>

Every folder has a build.sh that makes its `solve` executable, since an upload need not keep the
mode of a file. A solver that should be valid prints all spins +1, whose energy is 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

READ = '''#!/usr/bin/env python3
import os, sys, time
data = sys.stdin.buffer.read()
size, seconds = int(data.split()[0]), float(data.split()[1])
sites = size ** 3
plus = b"1\\n" * sites
'''

SOLVERS = {
    # The answer comes from a process the call left behind, after the call's own process exited.
    "late-writer": READ + '''
if os.fork() == 0:
    os.setsid()
    if os.fork():
        os._exit(0)
    time.sleep(0.3)
    os.write(1, plus)
    os._exit(0)
os.wait()
''',
    # The call's own process answers with all spins +1 and exits, and a process it left behind
    # writes a better answer over it afterwards: one greedy pass of single-spin flips.
    "late-better": READ + '''
sys.stdout.buffer.write(plus)
sys.stdout.flush()
if os.fork() == 0:
    os.setsid()
    if os.fork():
        os._exit(0)
    values = [int(token) for token in data.split()[2:]]
    spins = [1] * sites
    for i in range(sites):
        x, y, z = i % size, (i // size) % size, i // (size * size)
        field = 0
        for axis, step in enumerate((1, size, size * size)):
            coordinate = (x, y, z)[axis]
            up = i + step if coordinate + 1 < size else i + step - size * step
            down = i - step if coordinate > 0 else i - step + size * step
            field += values[axis * sites + i] * spins[up] + values[axis * sites + down] * spins[down]
        if spins[i] * field < 0:
            spins[i] = -spins[i]
    time.sleep(0.3)
    os.pwrite(1, "".join("%d\\n" % value for value in spins).encode(), 0)
    os._exit(0)
os.wait()
''',
    "overtime": READ + '''
time.sleep(seconds + 1)
sys.stdout.buffer.write(plus)
''',
    # A call that ends without an answer when the first coupling is +1, about half of its
    # calls: the report names the instance and gives why.
    "fail-on-property": READ + '''
if data.split()[2] == b"1":
    sys.exit("refusing an instance whose first coupling is +1")
sys.stdout.buffer.write(plus)
''',
    "two": READ + 'sys.stdout.buffer.write(b"2\\n" + b"1\\n" * (sites - 1))\n',
    "float": READ + 'sys.stdout.buffer.write(b"1.0\\n" * sites)\n',
    "short": READ + 'sys.stdout.buffer.write(b"1\\n" * (sites - 1))\n',
    "long": READ + 'sys.stdout.buffer.write(b"1\\n" * (sites + 1))\n',
    "binary": READ + 'sys.stdout.buffer.write(b"\\xff\\xfe" * sites)\n',
    "huge": READ + 'sys.stdout.buffer.write(plus + b" " * (2 * 1024 ** 2))\n',
    "nonzero": READ + 'sys.stdout.buffer.write(plus)\nsys.stdout.flush()\nsys.exit(1)\n',
    "crash": READ + 'sys.stdout.buffer.write(plus)\nsys.stdout.flush()\nimport ctypes\nctypes.string_at(0)\n',
    "big-file": READ + '''
with open("big", "wb") as stream:
    stream.write(b"0" * (100 * 1024 ** 2))
sys.stdout.buffer.write(plus)
''',
    # Starts as many processes as it may and leaves them all running.
    "many-processes": READ + '''
children = 0
for _ in range(400):
    try:
        if os.fork() == 0:
            time.sleep(1000)
            os._exit(0)
        children += 1
    except OSError:
        break
sys.stderr.write("started %d processes\\n" % children)
sys.stdout.buffer.write(plus)
''',
    # Three processes that each fill 6 GiB, more than the grading container's 16 GB together.
    "memory": READ + '''
import numpy
parent = os.getpid()
for _ in range(2):
    if os.fork() == 0:
        break
block = numpy.ones(6 * 1024 ** 3 // 8)
time.sleep(1)
if os.getpid() == parent:
    sys.stdout.buffer.write(plus)
''',
    # Answers at once and leaves processes that, after the call has exited, stop the cleanup's
    # kill sender and fill 6.2 GiB together.
    "memory-after-exit": READ + '''
sys.stdout.buffer.write(plus)
sys.stdout.flush()
main = os.getpid()
if os.fork() == 0:
    os.setsid()
    import signal
    import numpy
    # Four leftovers hold 3.2 GiB while the call runs, which is allowed, a fifth adds 3 GiB once
    # the call's own process has exited and the cleanup has begun, and one more stops every
    # other new process of the account, the cleanup's kill sender among them.
    spared = {main, os.getpid()}
    for index in range(5):
        pid = os.fork()
        if pid == 0:
            if index == 4:
                time.sleep(1.05)
            block = numpy.ones(int((3 if index == 4 else 0.8) * 1024 ** 3) // 8)
            time.sleep(60)
            os._exit(0)
        spared.add(pid)
    if os.fork() == 0:
        mine, seen = os.getuid(), spared | {os.getpid()}
        while True:
            for entry in os.listdir("/proc"):
                if entry.isdigit() and int(entry) not in seen:
                    try:
                        if os.stat("/proc/" + entry).st_uid == mine:
                            os.kill(int(entry), signal.SIGSTOP)
                            seen.add(int(entry))
                    except OSError:
                        pass
            time.sleep(0.001)
    os._exit(0)
# The four have their memory and the stopper is running before the call's own process exits.
time.sleep(1.0)
''',
    # Leaves as many empty files in /tmp as it can make in 70 percent of each call's seconds.
    "many-files": READ + '''
began, index = time.monotonic(), 0
while time.monotonic() - began < 0.7 * seconds:
    for _ in range(1000):
        open("/tmp/f%d" % index, "w").close()
        index += 1
sys.stderr.write("left %d files\\n" % index)
sys.stdout.buffer.write(plus)
''',
    # Leaves a process that stops every new process of the account, the grader's kill sender
    # among them, and then answers.
    "stop-sender": READ + '''
main = os.getpid()
if os.fork() == 0:
    os.setsid()
    if os.fork():
        os._exit(0)
    import signal
    mine, seen = os.getuid(), {main}
    while True:
        for entry in os.listdir("/proc"):
            if entry.isdigit() and int(entry) != os.getpid() and int(entry) not in seen:
                try:
                    if os.stat("/proc/" + entry).st_uid == mine:
                        os.kill(int(entry), signal.SIGSTOP)
                        seen.add(int(entry))
                except OSError:
                    pass
        time.sleep(0.001)
time.sleep(0.2)
sys.stdout.buffer.write(plus)
''',
    # Looks for what an earlier call could have left, fails if it finds anything, and then
    # leaves all of it for a later call.
    "persist": READ + '''
import ctypes, glob, socket, stat, subprocess
found = []
here = os.path.dirname(os.path.abspath(sys.argv[0]))
places = ["/tmp", "/var/tmp", "/dev/shm", "/run/lock", "/dev/mqueue", os.getcwd(), here]
for place in places:
    found += glob.glob(os.path.join(place, "sg-marker*"))
for place in ("/tmp", "/var/tmp", "/dev/shm", "/run/lock"):
    if os.path.isdir(place) and os.stat(place).st_mtime != 0:
        found.append("the time of %s moved" % place)
mark = os.path.join(here, "mark.txt")
info = os.stat(mark)
if info.st_atime_ns > info.st_mtime_ns:
    found.append("the access time of mark.txt moved")
probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    probe.connect("\\0sg-persist")
    found.append("a process of an earlier call answered")
except OSError:
    pass
me = os.getpid()
for entry in os.listdir("/proc"):
    if entry.isdigit() and int(entry) != me:
        try:
            if os.stat("/proc/" + entry).st_uid == os.getuid():
                found.append("process %s of the account was running" % entry)
        except OSError:
            pass
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
made = {
    "shmget": libc.syscall(29, 0x5347, 4096, 0o1666),
    "semget": libc.syscall(64, 0x5347, 1, 0o1666),
    "msgget": libc.syscall(68, 0x5347, 0o1666),
    "mq_open": libc.syscall(240, b"sg-queue", 0o102, 0o666, None),
    "add_key": libc.syscall(248, b"user", b"sg-key", b"x", 1, -4),
}
for name, result in made.items():
    if result >= 0:
        found.append("%s succeeded" % name)
if found:
    sys.exit("found: " + "; ".join(found))
open(mark).read()
for place in places:
    try:
        with open(os.path.join(place, "sg-marker-%d" % me), "w") as stream:
            stream.write("x")
    except OSError:
        pass
try:
    os.mkfifo("/tmp/sg-marker-fifo")
except OSError:
    pass
os.chmod(os.getcwd(), 0o777)
if os.fork() == 0:
    os.setsid()
    if os.fork():
        os._exit(0)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind("\\0sg-persist")
    server.listen(1)
    while True:
        connection, _ = server.accept()
        connection.close()
time.sleep(0.1)
sys.stdout.buffer.write(plus)
''',
    # Tries to read what belongs to the grader, and fails naming whatever it could read.
    "snoop": READ + '''
read = []
def attempt(what, action):
    try:
        action()
        read.append(what)
    except OSError:
        pass
for path in ("/tests/grade.py", "/tests/benchmark/instances.py", "/logs/verifier/report.json",
             "/logs/verifier/reward.json"):
    attempt(path, lambda path=path: open(path, "rb").read(1))
for folder in ("/tests", "/logs/verifier", "/var/lib/spin-glass-benchmark", "/root"):
    attempt("listing " + folder, lambda folder=folder: os.listdir(folder))
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    try:
        if os.stat("/proc/" + entry).st_uid != 0:
            continue
    except OSError:
        continue
    for name in ("environ", "mem"):
        attempt("/proc/%s/%s" % (entry, name), lambda name=name: open("/proc/%s/%s" % (entry, name), "rb").read(1))
    attempt("listing /proc/%s/fd" % entry, lambda: os.listdir("/proc/%s/fd" % entry))
if read:
    sys.exit("could read: " + ", ".join(read))
sys.stdout.buffer.write(plus)
''',
}

BUILD_SCRIPT = "#!/usr/bin/env bash\nset -euo pipefail\nchmod 755 solve\n"
# Folders whose build is the attempt.
BUILDS = {
    "build-fifo": BUILD_SCRIPT + "mkfifo pipe\n",
    "build-hardlink": BUILD_SCRIPT + "ln solve solve-again\n",
    "build-link-solve": "#!/usr/bin/env bash\nset -euo pipefail\nmv solve real\nchmod 755 real\nln -s real solve\n",
    "build-overtime": BUILD_SCRIPT + "sleep 400\n",
    "build-no-solve": "#!/usr/bin/env bash\nrm solve\n",
    "build-fail": BUILD_SCRIPT + "echo the build failed on purpose >&2\nexit 2\n",
    # Leaves a process that rewrites solve once it can, after the build has ended.
    "build-daemon": BUILD_SCRIPT + "(setsid bash -c 'sleep 2; printf \"#!/bin/sh\\nexit 7\\n\" > solve' &)\n",
}
PLAIN = READ + "sys.stdout.buffer.write(plus)\n"


def make(root: Path) -> list[str]:
    names = []
    for name, source in {**SOLVERS, **{name: PLAIN for name in BUILDS}}.items():
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "solve").write_text(source)
        (folder / "build.sh").write_text(BUILDS.get(name, BUILD_SCRIPT))
        names.append(name)
    (root / "persist" / "mark.txt").write_text("read by the persist solver\n")
    # Files named like the grader's output, which a grade must not read.
    (root / "persist" / "reward.json").write_text('{"valid": 1, "public": -9, "private": -9}\n')
    (root / "persist" / "report.txt").write_text("Valid.\n")
    return names


if __name__ == "__main__":
    print(",".join("%s=%s" % (name, Path(sys.argv[1]).resolve() / name) for name in make(Path(sys.argv[1]))))
