"""Tests of the grading code, run as root in the grading image (README.md, "Validation"). They are
no part of a grade."""
from __future__ import annotations

import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, "/tests/benchmark")
from instances import BadSpins, draw, energy, instance_text, parse_spins  # noqa: E402
import measure  # noqa: E402
import sandbox  # noqa: E402

PLAIN = """#!/usr/bin/env python3
import sys
data = sys.stdin.buffer.read()
sys.stdout.write("1\\n" * int(data.split()[0]) ** 3)
"""


def brute_energy(size, couplings, spins):
    """The energy summed over each site's six bonds, every bond counted from both ends."""
    sites = size**3
    total = 0
    for i in range(sites):
        x, y, z = i % size, (i // size) % size, i // size**2
        for axis in range(3):
            step = [0, 0, 0]
            step[axis] = 1
            j = (x + step[0]) % size + size * ((y + step[1]) % size) + size**2 * ((z + step[2]) % size)
            back = [x, y, z]
            back[axis] = (back[axis] - 1) % size
            k = back[0] + size * back[1] + size**2 * back[2]
            total -= couplings[axis * sites + i] * spins[i] * spins[j]
            total -= couplings[axis * sites + k] * spins[k] * spins[i]
    return total // 2


class Instances(unittest.TestCase):
    def test_balanced_and_repeatable(self):
        for size in (12, 16, 20):
            couplings = draw(size, 7)
            self.assertEqual(len(couplings), 3 * size**3)
            self.assertEqual(sum(couplings), 0)
            self.assertEqual(couplings, draw(size, 7))
            self.assertNotEqual(couplings, draw(size, 8))

    def test_energy(self):
        rng = random.Random(1)
        for size in (2, 3, 4, 5):
            couplings = draw(size, size)
            for _ in range(5):
                spins = [rng.choice((1, -1)) for _ in range(size**3)]
                value = energy(size, couplings, spins)
                self.assertEqual(value, brute_energy(size, couplings, spins))
                self.assertEqual(value, energy(size, couplings, [-s for s in spins]))
        self.assertEqual(energy(4, [1] * 192, [1] * 64), -192)

    def test_text(self):
        couplings = draw(4, 3)
        lines = instance_text(4, couplings, 2.0).decode().splitlines()
        self.assertEqual(lines[0], "4 2")
        self.assertEqual([int(v) for line in lines[1:] for v in line.split(" ")], couplings)

    def test_parse(self):
        self.assertEqual(parse_spins(b"1 +1\n-1\t1\n", 4), [1, 1, -1, 1])
        for bad in (b"1 1 1", b"1 1 1 1 1", b"1 1 1 2", b"1 1 1 1.0", b"1 1 1 \xff", b"1 1 1 --1"):
            with self.assertRaises(BadSpins):
                parse_spins(bad, 4)


class SentFolder(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "solve").write_text(PLAIN)

    def tearDown(self):
        shutil.rmtree(self.root)

    def refused(self, fragment):
        with self.assertRaises(sandbox.SubmissionError) as caught:
            measure.solver_files(self.root)
        self.assertIn(fragment, str(caught.exception))

    def test_plain(self):
        (self.root / ".gitignore").write_text("solve\n")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "x").symlink_to("/etc/passwd")
        self.assertEqual(sorted(str(r) for _, r in measure.solver_files(self.root)), [".gitignore", "solve"])

    def test_link(self):
        (self.root / "data").symlink_to("/etc/passwd")
        self.refused("link or a special file")

    def test_hard_link(self):
        os.link(self.root / "solve", self.root / "again")
        self.refused("hard link")

    def test_fifo(self):
        os.mkfifo(self.root / "pipe")
        self.refused("link or a special file")

    def test_name(self):
        (self.root / "a b").write_text("x")
        self.refused("a name")

    def test_size(self):
        (self.root / "big").write_bytes(b"0" * (measure.MAX_BYTES + 1))
        self.refused("over 64 MiB")

    def test_entries(self):
        for index in range(measure.MAX_ENTRIES + 1):
            (self.root / ("f%d" % index)).write_text("")
        self.refused("more than 2000 entries")


class Grade(unittest.TestCase):
    """Builds and calls under the grade's account, in the grading image."""

    @classmethod
    def setUpClass(cls):
        sandbox.initialize()

    def build(self, files, build_script=None):
        source = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, source)
        for name, text in files.items():
            (source / name).write_text(text)
            (source / name).chmod(0o755)
        if build_script is not None:
            (source / "build.sh").write_text(build_script)
        folder = sandbox.work_folder(sandbox.ACCOUNT, "solver-")
        root = folder.__enter__()
        self.addCleanup(folder.__exit__, None, None, None)
        return measure.build(source, root, sandbox.ACCOUNT)

    def test_plain_call(self):
        tree, times, _ = self.build({"solve": PLAIN})
        result = measure.call(tree, times, 4, draw(4, 1), 2.0, sandbox.ACCOUNT)
        self.assertEqual(result["energy_per_spin"], 0.0)
        self.assertEqual(os.stat(tree).st_uid, 0)
        self.assertEqual(os.stat(tree / "solve").st_mode & 0o777, 0o555)

    def test_build_cannot_change_solve_later(self):
        script = "(setsid bash -c 'sleep 1; echo exit 7 > solve' &)\n"
        tree, times, _ = self.build({"solve": PLAIN}, script)
        subprocess.run(["sleep", "2"])
        self.assertEqual((tree / "solve").read_text(), PLAIN)

    def test_build_special_files(self):
        for script, fragment in (("mkfifo pipe\n", "special file"), ("ln solve again\n", "hard link"),
                                 ("rm solve\nln -s /bin/true solve\n", "not a link"),
                                 ("rm solve\n", "no file named solve"), ("exit 3\n", "exit status 3")):
            with self.assertRaises(sandbox.SubmissionError) as caught:
                self.build({"solve": PLAIN}, script)
            self.assertIn(fragment, str(caught.exception))

    def test_deep_folder_is_removed(self):
        deep = """#!/usr/bin/env python3
import os, sys
data = sys.stdin.buffer.read()
for _ in range(3000):
    os.mkdir("d")
    os.chdir("d")
sys.stdout.write("1\\n" * int(data.split()[0]) ** 3)
"""
        tree, times, _ = self.build({"solve": deep})
        result = measure.call(tree, times, 4, draw(4, 1), 4.0, sandbox.ACCOUNT)
        self.assertEqual(result["energy_per_spin"], 0.0)

    def test_output_read_at_exit(self):
        late = """#!/usr/bin/env python3
import os, sys, time
data = sys.stdin.buffer.read()
if os.fork() == 0:
    os.setsid()
    time.sleep(0.3)
    os.write(1, b"1\\n" * int(data.split()[0]) ** 3)
    os._exit(0)
"""
        tree, times, _ = self.build({"solve": late})
        result = measure.call(tree, times, 4, draw(4, 1), 2.0, sandbox.ACCOUNT)
        self.assertIn("has 0 values", result["error"])

    def test_memory_limit(self):
        hog = """#!/usr/bin/env python3
import os, sys, time
import numpy
data = sys.stdin.buffer.read()
for _ in range(2):
    if os.fork() == 0:
        break
block = numpy.ones(6 * 1024 ** 3 // 8)
time.sleep(5)
"""
        tree, times, _ = self.build({"solve": hog})
        result = measure.call(tree, times, 4, draw(4, 1), 8.0, sandbox.ACCOUNT)
        self.assertIn("more than 4 GiB", result["error"])
        self.assertLess(sandbox.memory_in_use(), sandbox._memory_at_start[0] + 1024**3)

    def test_memory_after_exit(self):
        late = """#!/usr/bin/env python3
import os, sys, time
data = sys.stdin.buffer.read()
sys.stdout.write("1\\n" * int(data.split()[0]) ** 3)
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
"""
        tree, times, _ = self.build({"solve": late})
        result = measure.call(tree, times, 4, draw(4, 1), 8.0, sandbox.ACCOUNT)
        # The memory is watched through the cleanup, which the stopped sender holds up for a
        # second, so the fillers are killed before the container runs out.
        self.assertEqual(result.get("error"), "its processes held more than 4 GiB of memory together")
        self.assertLess(sandbox.memory_in_use(), sandbox._memory_at_start[0] + 1024**3)

    def test_many_files(self):
        many = """#!/usr/bin/env python3
import os, sys
data = sys.stdin.buffer.read()
for index in range(30000):
    open("/tmp/f%d" % index, "w").close()
sys.stdout.write("1\\n" * int(data.split()[0]) ** 3)
"""
        tree, times, _ = self.build({"solve": many})
        result = measure.call(tree, times, 4, draw(4, 1), 8.0, sandbox.ACCOUNT)
        self.assertEqual(result["energy_per_spin"], 0.0)
        self.assertEqual([name for name in os.listdir("/tmp") if name.startswith("f")], [])

    def test_time_limit(self):
        slow = "#!/bin/sh\nsleep 5\n"
        tree, times, _ = self.build({"solve": slow})
        result = measure.call(tree, times, 4, draw(4, 1), 1.0, sandbox.ACCOUNT)
        self.assertIn("still running", result["error"])
        self.assertLess(result["seconds"], 1.5)


if __name__ == "__main__":
    unittest.main()
