"""A box that lives for one episode and its test, as the container Harbor starts for a task: its image's ENTRYPOINT
started with `sh -c "sleep infinity"` in place of its CMD, every command run with `docker exec` as the image's user,
and the test run in the same container afterwards, beside whatever the episode left running.

- boot (BOOT, run by the judge's root): a child makes a user namespace, whose ids 0 to 65535 the root maps onto the
  box's base to base + 65535 (a range no other box in flight has, store.take_base), so the copy's owners (store.py) are
  the image's own inside. The namespace is made as root, so the root writing the maps is its owner: the kernel asks the
  writer for CAP_SYS_ADMIN in the new namespace, which a container's root without CAP_SYS_ADMIN of its own then still
  has. The child takes root inside, then makes mount, PID, network, IPC, UTS and (where the runtime has them) cgroup
  namespaces and forks the PID namespace's first process. That process mounts proc, a /dev of the box's own as Docker
  makes a container's (DEV: a small tmpfs with null, zero, full, random, urandom and tty bound from the judge's,
  Docker's links, a terminal pool, a 64 MiB /dev/shm and a /dev/mqueue the box's root owns; never the judge's other
  devices or its /dev/shm) a read-only /sys with a read-only cgroup tree of its own at /sys/fs/cgroup (cgroup2, else the
  judge's bound read only), as Docker mounts one, binds the judge's tools read only (the static tmux and its terminfo,
  TOOLS), binds the test runtime behind the box's gate (below), pivots into the copy, detaches the old root, sets the
  hostname, brings the loopback interface up (Docker's `network_mode: none` leaves only that one), puts back the limits
  Docker's defaults give a container (harden.py: masked and read-only /proc paths, then the seccomp filter; then
  Docker's default capabilities alone, docker_caps) and then becomes the image's own `sh -c "sleep infinity"`, the
  command Harbor's compose file gives the container, with an environment of its own: every process the episode leaves
  behind is reparented to it, and Debian's dash, which forks the sleep and waits, reaps them, as there. It dies with the
  child (PR_SET_PDEATHSIG, which the exec keeps), and the whole namespace with it. The child reports the first process's
  pid, and the judge its start time.
- exec (JOIN, run by the judge's root for each command, with none of the task's environment): opens the box's namespace
  files and root (as the user namespace's owner it may), checks the first process is still the box's, enters the user
  namespace and then the others, changes root to the box's, closes every other descriptor and takes root inside, an id
  in the box's range, and forks. The child, in the box's PID namespace, takes the box's limits (harden.py's seccomp
  filter, Docker's capabilities), the user's ids and groups inside (base + id outside), and runs `sh -c COMMAND` in the
  working directory with the given environment, applied only there. No process the box can see ever holds the judge's
  credentials. Just before the command starts, the child writes one byte on a descriptor the judge passes and closes it,
  so the command can neither see nor write it: no byte means the box could not be entered (EntryFailed), never a
  command's result. A command past its timeout has its process group killed.
- spawn: exec that is not waited on, for the image's ENTRYPOINT at the box's start.
- CPUs: a box whose item declares its CPUs (task.toml [environment] cpus, else none) runs on that many of the judge's
  (sched affinity, set by the boot and by each exec before it enters), so what counts CPUs by affinity (nproc, Go's
  GOMAXPROCS, Rust's and the JVM's) follows the item, and every command's environment has OMP_NUM_THREADS and
  PYTHON_CPU_COUNT at that count where the item sets none: OpenMP, the BLAS libraries, numexpr, PyTorch and Arrow's
  pools size themselves by the first, and Python's os.cpu_count() (3.13 and later) and the pools that default to it by
  the second (an Arrow reader under a 3 GiB address-space cap aborts when it sizes its pool by all of the judge's
  CPUs). The files a program counts CPUs from, sysfs's online, possible and present and /proc/cpuinfo, stay the
  system's, as in Docker with --cpus: files bound over them that listed the box's CPUs (8-11, say) while its CPUs kept
  their numbers would have TensorFlow Serving, which sizes per-CPU tables from the count and indexes them by CPU
  number, corrupt its memory. An item that declares none sees every CPU the judge has, as a container with no limit
  does. Every box's processes also get the judge's root's process limit lifted where it may (RLIMIT_NPROC), as a
  container's root has none: its ids outside are the box's, not root's, and the boxes in flight would otherwise share
  one count.
- the test runtime: the judge's offline Python and pytest (TEST_RUNTIME, /.tw-tests) are bound read only under a
  folder of the box's own (the gate), which the judge's root owns, so the box sees a folder it can't enter: the
  episode never sees the runtime, which no task's image has. open_runtime() opens the gate for the test. The runtime
  sits at the top of the file system, where the box can't rename a folder above it to put another tree at its path.
- pinning /tests: the test's files are written by the judge's root (store.write_tests), which the box can't change; the
  grading command's child checks /tests is still the folder the judge wrote (its inode) and binds it onto itself, so
  the episode's processes, still running, can't put another in its place before the test reads it.
- stop: kills the first process, and with it every process in the box.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from harbor_judge import store

BASE = store.BASE
TOOLS = os.environ.get("TW2_TOOLS", "/opt/tw2-tools")  # the static tmux and terminfo, bound read only at this path
TEST_RUNTIME = os.environ.get("TW_TEST_RUNTIME", "/.tw-tests")
PYTHON = os.environ.get("TW_ENTER_PYTHON", sys.executable)
# the joiner itself runs as root before it drops, so it gets none of the task's environment (LD_* and the like)
JOINER_ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"}
MAX_OUTPUT = 64 << 20  # per stream
ENTRY_FAILED = 125
ENTERED, TAMPERED = b"1", b"t"
# the box's limits (harden.py): its text goes in front of BOOT's and JOIN's
HARDEN = (Path(__file__).resolve().parent / "harden.py").read_text()
# the box's /dev, as Docker (runc) makes a container's: these devices bound from the judge's, these links; with a
# terminal pool, /dev/shm and /dev/mqueue of the box's own (BOOT, first)
DEV = {"nodes": ["null", "zero", "full", "random", "urandom", "tty"],
       "links": {"fd": "/proc/self/fd", "stdin": "/proc/self/fd/0", "stdout": "/proc/self/fd/1",
                 "stderr": "/proc/self/fd/2", "core": "/proc/kcore", "ptmx": "pts/ptmx"}}
_next_cpu = 0


# what a box's commands get at the box's CPU count where the item sets none (the module's docstring, CPUs)
CPU_COUNT_VARIABLES = ("OMP_NUM_THREADS", "PYTHON_CPU_COUNT")


def cpu_share(declared) -> list[int]:
    """The judge's CPUs a box runs on, for an item that declares `declared` (task.toml cpus, rounded up; capped at the
    judge's): the next ones round the judge's set, so boxes in flight at once spread over it. [] when the item declares
    none: the box sees every CPU the judge has (the module docstring)."""
    global _next_cpu
    if not declared:
        return []
    have = sorted(os.sched_getaffinity(0))
    n = min(math.ceil(float(declared)), len(have))
    share = sorted(have[(_next_cpu + k) % len(have)] for k in range(n))
    _next_cpu = (_next_cpu + n) % len(have)
    return share


class EntryFailed(RuntimeError):
    """The box could not be entered: the command never ran, so what it printed is not a result."""


_COMMON = r'''
import ctypes, ctypes.util, errno, fcntl, json, os, signal, socket, struct, sys, time
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 1, 2, 4, 8, 32, 4096, 16384, 1 << 18
MNT_DETACH = 2
SYS_PIVOT_ROOT = 155  # x86-64
CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWIPC, CLONE_NEWUSER, CLONE_NEWPID, CLONE_NEWNET = (
    0x00020000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000)
CLONE_NEWCGROUP = 0x02000000
PR_SET_PDEATHSIG, PR_SET_DUMPABLE = 1, 4
IDS = 65536
libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)


def fail(what):
    raise OSError(ctypes.get_errno(), f"{what}: {os.strerror(ctypes.get_errno())}")


def mount(source, target, fstype=None, flags=0, data=None):
    enc = lambda s: s.encode() if isinstance(s, str) else s  # noqa: E731
    if libc.mount(enc(source), enc(target), enc(fstype), ctypes.c_ulong(flags), enc(data)) != 0:
        fail(f"mount {source} {target}")


def bind_read_only(source, target):
    mount(source, target, None, MS_BIND | MS_REC)
    for extra in (0, MS_NOSUID | MS_NODEV):
        try:
            mount(None, target, None, MS_REMOUNT | MS_BIND | MS_RDONLY | extra)
            return
        except OSError:
            continue
    fail(f"read-only remount of {target}")


def status_code(status):
    return os.waitstatus_to_exitcode(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)


def confine(cpus):
    """The box's CPUs (sched affinity) and no process limit (RLIMIT_NPROC), by the judge's root before it enters or
    makes the box, so every process in it inherits them; best effort where the sandbox refuses either."""
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass
    import resource
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except (OSError, ValueError):
        try:
            hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
            resource.setrlimit(resource.RLIMIT_NPROC, (hard, hard))
        except (OSError, ValueError):
            pass


# the capabilities Docker gives a container's root by default: CHOWN, DAC_OVERRIDE, FOWNER, FSETID, KILL, SETGID, SETUID,
# SETPCAP, NET_BIND_SERVICE, NET_RAW, SYS_CHROOT, MKNOD, AUDIT_WRITE, SETFCAP
DOCKER_CAPS = (0, 1, 3, 4, 5, 6, 7, 8, 10, 13, 18, 27, 29, 31)
PR_CAPBSET_DROP, PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL = 24, 47, 4


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]


def docker_caps():
    """Root in the box keeps only Docker's default capabilities, as a container's root does (no CAP_SYS_PTRACE, no
    CAP_SYS_ADMIN): the bounding set and the inheritable set cut to them and the ambient set cleared, so the command
    this process execs as root gets those alone; after the box's own steps that need more (mounts, the seccomp filter).
    Root in the box still can't make device nodes: a user namespace never may."""
    for cap in range(64):
        if cap not in DOCKER_CAPS and libc.prctl(PR_CAPBSET_DROP, cap, 0, 0, 0) != 0:
            if ctypes.get_errno() == errno.EINVAL:  # past the kernel's last capability
                break
            fail(f"dropping capability {cap} from the bounding set")
    header, data = _CapHeader(0x20080522, 0), (_CapData * 2)()
    if libc.capget(ctypes.byref(header), data) != 0:
        fail("capget")
    keep = sum(1 << cap for cap in DOCKER_CAPS)
    for i in (0, 1):
        data[i].inheritable &= (keep >> (32 * i)) & 0xFFFFFFFF
    if libc.capset(ctypes.byref(header), data) != 0:
        fail("capset")
    libc.prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0)


def started(pid):
    """A process's start time (field 22 of /proc/<pid>/stat), which tells it from a later process with its pid."""
    with open(f"/proc/{pid}/stat") as f:
        return int(f.read().rsplit(")", 1)[1].split()[19])
'''

BOOT = _COMMON + HARDEN + f"\nDEV = {json.dumps(DEV)}\n" + r'''

def loopback_up():
    SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        req = struct.pack("16sh", b"lo", 0)
        flags = struct.unpack("16sh", fcntl.ioctl(s.fileno(), SIOCGIFFLAGS, req))[1]
        fcntl.ioctl(s.fileno(), SIOCSIFFLAGS, struct.pack("16sh", b"lo", flags | IFF_UP))
        return
    except OSError:
        pass  # gVisor (Modal) refuses the ioctl (ENOTTY) and takes the same change over netlink
    finally:
        s.close()
    loopback_up_netlink()


def loopback_up_netlink():
    """`ip link set lo up` as one RTM_NEWLINK request: the loopback (always index 1 in a new network namespace) with
    IFF_UP set. Where the runtime gives the loopback its 127.0.0.1 when it comes up (gVisor does), nothing more."""
    RTM_NEWLINK, NLM_F_REQUEST, NLM_F_ACK, NLMSG_ERROR, IFF_UP = 16, 1, 4, 2, 0x1
    s = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0)  # NETLINK_ROUTE
    try:
        body = struct.pack("BBHiII", socket.AF_UNSPEC, 0, 0, 1, IFF_UP, IFF_UP)  # ifinfomsg
        s.send(struct.pack("IHHII", 16 + len(body), RTM_NEWLINK, NLM_F_REQUEST | NLM_F_ACK, 1, 0) + body)
        reply = s.recv(4096)
        kind = struct.unpack_from("IHHII", reply)[1]
        code = struct.unpack_from("i", reply, 16)[0] if kind == NLMSG_ERROR else 0
        if code:
            raise OSError(-code, f"RTM_NEWLINK for lo: {os.strerror(-code)}")
    finally:
        s.close()


def first(root, hostname, binds, gate, ready_fd):
    libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    # taking root inside changed this process's ids, which made it undumpable; dumpable again, the judge's root, the
    # user namespace's owner, may open its namespace files without CAP_SYS_PTRACE of its own. It holds nothing beyond
    # what root in the box holds anyway.
    libc.prctl(PR_SET_DUMPABLE, 1)
    mount(None, "/", None, MS_REC | MS_PRIVATE)
    mount(root, root, None, MS_BIND | MS_REC)
    for name in ("proc", "dev"):
        os.makedirs(os.path.join(root, name), exist_ok=True)
    mount("proc", os.path.join(root, "proc"), "proc", MS_NOSUID | MS_NODEV)
    dev = os.path.join(root, "dev")
    mount("tmpfs", dev, "tmpfs", MS_NOSUID, "mode=755,size=65536k")
    for name in DEV["nodes"]:
        target = os.path.join(dev, name)
        os.close(os.open(target, os.O_CREAT | os.O_WRONLY, 0o666))
        mount(f"/dev/{name}", target, None, MS_BIND)
    for name, to in DEV["links"].items():
        os.symlink(to, os.path.join(dev, name))
    # a terminal pool of the box's own, as Docker gives each container: the judge's pool belongs to the judge's
    # namespace, where the box cannot hand a terminal to its tty group (sudo, which opens one under a terminal, fails)
    for name in ("pts", "shm", "mqueue"):
        os.makedirs(os.path.join(dev, name))
    mount("devpts", os.path.join(dev, "pts"), "devpts", MS_NOSUID | MS_NOEXEC,
          "newinstance,ptmxmode=0666,mode=0620,gid=5")
    # Docker's /dev/shm: the box's own, which its root owns and may chmod (checkers that harden their temp space do)
    mount("shm", os.path.join(dev, "shm"), "tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC, "mode=1777,size=65536k")
    # Docker's /dev/mqueue, of the box's own IPC namespace, which its root may chmod as a container's root may
    # (checkers that harden their temp space do); where the sandbox runtime's mqueue file system won't let it, a
    # tmpfs of the box's own in its place: POSIX queues never go through the mount
    mq = os.path.join(dev, "mqueue")
    try:
        mount("mqueue", mq, "mqueue", MS_NOSUID | MS_NODEV | MS_NOEXEC)
        os.chmod(mq, 0o1777)
    except OSError:
        libc.umount2(mq.encode(), MNT_DETACH)
        try:
            mount("mqueue", mq, "tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC, "mode=1777,size=64k")
        except OSError:
            pass
    try:  # read-only sysfs of the box's own network namespace, as Docker gives a container; best effort
        os.makedirs(os.path.join(root, "sys"), exist_ok=True)
        mount("sysfs", os.path.join(root, "sys"), "sysfs", MS_RDONLY | MS_NOSUID | MS_NODEV)
    except OSError:
        pass
    # the box's cgroup tree, read only, as Docker mounts one: cgroup2 of the box's own cgroup namespace, else the
    # judge's tree bound read only; best effort (systemd and others read it)
    cgroup = os.path.join(root, "sys", "fs", "cgroup")
    if os.path.isdir(cgroup):
        try:
            mount("cgroup2", cgroup, "cgroup2", MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC)
        except OSError:
            try:
                bind_read_only("/sys/fs/cgroup", cgroup)
            except OSError:
                pass
    for bind in binds:
        target = root + bind
        os.makedirs(target, exist_ok=True)
        bind_read_only(bind, target)
    if gate:
        # the gate, the judge's root's own folder (searchable now, closed by the judge once the box is up), at the
        # runtime's path; the runtime's folders bound read only inside it
        target = root + gate["at"]
        os.makedirs(target, exist_ok=True)
        mount(gate["dir"], target, None, MS_BIND)
        for name in gate["children"]:
            bind_read_only(os.path.join(gate["runtime"], name), os.path.join(target, name))
    os.chdir(root)
    os.makedirs(".tw_oldroot", exist_ok=True)
    if libc.syscall(SYS_PIVOT_ROOT, b".", b".tw_oldroot") != 0:
        fail("pivot_root (refusing chroot: the box is entered through its mount namespace's root)")
    os.chdir("/")
    if libc.umount2(b"/.tw_oldroot", MNT_DETACH) != 0:
        fail("umount2 of the old root (refusing to run with it reachable)")
    os.rmdir("/.tw_oldroot")
    if hostname:
        libc.sethostname(hostname.encode(), len(hostname.encode()))
    try:  # some sandbox runtimes bring a new network namespace's loopback up themselves, and refuse the ioctl
        loopback_up()
    except OSError:
        pass
    # Docker's limits, which the judge's own container gave up (harden.py); in this process too, since the box's root
    # may trace it
    mask_proc()
    seccomp_filter()
    docker_caps()
    os.write(ready_fd, b"r")
    for fd in range(3, 1024):
        try:
            os.close(fd)
        except OSError:
            pass
    devnull = os.open("/dev/null", os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    # the box's first process becomes the image's own `sh -c "sleep infinity"`, the command Harbor's compose file gives
    # the container (which the image's ENTRYPOINT execs): Debian's and Ubuntu's dash forks the sleep and waits, and so
    # reaps whatever the episode orphans, as there; a sh that execs its last command (bash, busybox) leaves PID 1 a
    # sleep that reaps nothing, as there too. With an environment of its own, never the judge's.
    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOSTNAME": hostname or "",
           "HOME": "/root"}
    sleeps = [p for p in ("/bin/sleep", "/usr/bin/sleep") if os.path.isfile(p) and os.access(p, os.X_OK)]
    for argv in ([["/bin/sh", "sh", "-c", "sleep infinity"]] if sleeps and os.access("/bin/sh", os.X_OK) else []) + [
            [p, "sleep", "infinity"] for p in sleeps]:
        try:
            os.execve(argv[0], argv[1:], env)
        except OSError:
            pass
    while True:  # an image with no sleep: reap whatever the episode leaves behind
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            time.sleep(1)
        except InterruptedError:
            pass


def main():
    base, root, hostname = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    binds, gate, cpus = json.loads(sys.argv[4]), json.loads(sys.argv[5]), json.loads(sys.argv[6])
    ready_r, ready_w = os.pipe()
    go_r, go_w = os.pipe()
    pid_r, pid_w = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(ready_r); os.close(go_w); os.close(pid_r)
        try:
            os.setsid()
            confine(cpus)
            # the user namespace is made by the judge's root, so the root that writes its id maps is its owner and
            # holds CAP_SYS_ADMIN in it, which the kernel asks of the writer (a container's root usually has no
            # CAP_SYS_ADMIN of its own); then the child takes root inside, which is the unprivileged BASE outside
            if libc.unshare(CLONE_NEWUSER) != 0:
                fail("unshare of the user namespace")
            os.write(ready_w, b"u")
            if os.read(go_r, 1) != b"g":
                raise RuntimeError("the id maps were not written")
            os.setgroups([])
            os.setresgid(0, 0, 0)
            os.setresuid(0, 0, 0)
            if libc.unshare(CLONE_NEWNS | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS | CLONE_NEWPID) != 0:
                fail("unshare of the mount, network, IPC, UTS and PID namespaces")
            libc.unshare(CLONE_NEWCGROUP)  # the box's own cgroup tree, as Docker's private cgroupns; best effort
            up_r, up_w = os.pipe()
            init = os.fork()
            if init == 0:
                os.close(pid_w)
                os.close(up_r)
                try:
                    first(root, hostname, binds, gate, up_w)
                except BaseException as e:  # noqa: BLE001
                    os.write(2, f"box init failed: {type(e).__name__}: {e}\n".encode())
                os._exit(125)
            os.close(up_w)
            if os.read(up_r, 1) != b"r":
                raise RuntimeError("the box's first process failed before it was ready")
            os.close(up_r)
            os.write(pid_w, str(init).encode())
            os.close(pid_w)
            for fd in (0, 1, 2):
                os.dup2(os.open("/dev/null", os.O_RDWR), fd)
            _, status = os.waitpid(init, 0)
            os._exit(status_code(status))
        except BaseException as e:  # noqa: BLE001
            os.write(2, f"box failed: {type(e).__name__}: {e}\n".encode())
            os._exit(125)
    os.close(ready_w); os.close(go_r); os.close(pid_w)
    if os.read(ready_r, 1) != b"u":
        sys.exit("box failed before its user namespace")
    try:
        for name in ("uid_map", "gid_map"):
            with open(f"/proc/{child}/{name}", "w") as f:
                f.write(f"0 {base} {IDS}\n")
    except OSError as e:  # e.g. EPERM in a container without CAP_SYS_ADMIN: the child is told by the closed pipe
        sys.exit(f"box failed: writing the id maps: {type(e).__name__}: {e}")
    os.write(go_w, b"g")
    os.close(go_w)
    report = os.read(pid_r, 64).split()
    if len(report) != 1:
        _, status = os.waitpid(child, 0)
        sys.exit(f"box failed before it was ready ({status_code(status)})")
    init = int(report[0])
    try:
        cpus = len(os.sched_getaffinity(init))
    except OSError:
        cpus = 0
    print(json.dumps({"init": init, "keeper": child, "started": started(init), "cpus": cpus}), flush=True)

main()
'''

JOIN = _COMMON + HARDEN + r'''
O_PATH = getattr(os, "O_PATH", 0o10000000)
ENTRY_FAILED = 125


def main():
    base, init, start = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    uid, gid, groups = int(sys.argv[4]), int(sys.argv[5]), json.loads(sys.argv[6])
    cwd, command, env = sys.argv[7], sys.argv[8], json.loads(sys.argv[9])
    report, pin, cpus = int(sys.argv[10]), json.loads(sys.argv[11]), json.loads(sys.argv[12])
    confine(cpus)
    fds = {}
    for name in ("user", "mnt", "pid", "net", "ipc", "uts"):
        fds[name] = os.open(f"/proc/{init}/ns/{name}", os.O_RDONLY | os.O_CLOEXEC)
    try:  # the box's cgroup namespace, where the runtime gives one
        cgroup_fd = os.open(f"/proc/{init}/ns/cgroup", os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        cgroup_fd = None
    rootfd = os.open(f"/proc/{init}/root", O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    if started(init) != start:  # checked after opening: the descriptors are the box's first process's, not a successor's
        sys.exit("the box is gone (its first process's pid now names another process)")
    for name, flag in (("user", CLONE_NEWUSER), ("mnt", CLONE_NEWNS), ("net", CLONE_NEWNET), ("ipc", CLONE_NEWIPC),
                       ("uts", CLONE_NEWUTS), ("pid", CLONE_NEWPID)):
        if libc.setns(fds[name], flag) != 0:
            fail(f"setns {name}")
        os.close(fds[name])
        if name == "uts" and cgroup_fd is not None:
            libc.setns(cgroup_fd, CLONE_NEWCGROUP)
            os.close(cgroup_fd)
    os.fchdir(rootfd)
    os.chroot(".")
    os.close(rootfd)
    os.closerange(3, report)
    os.closerange(report + 1, 1 << 16)
    # root inside, an id in the box's range, before the fork that enters the PID namespace: no process in the box
    # holds the judge's own ids
    os.setgroups([])
    os.setresgid(0, 0, 0)
    os.setresuid(0, 0, 0)
    child = os.fork()
    if child == 0:
        try:
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
            if pin:
                # the folder the judge wrote (its inode), bound onto its own path: the box can't move it away now
                try:
                    fd = os.open(pin["path"], O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
                    ours = os.fstat(fd).st_ino == pin["ino"]
                except OSError:
                    fd, ours = None, False
                if ours:
                    try:
                        mount(f"/proc/self/fd/{fd}", pin["path"], None, MS_BIND)
                    except OSError:
                        pass  # checked again below all the same
                    os.close(fd)
                    try:
                        ours = os.stat(pin["path"]).st_ino == pin["ino"]
                    except OSError:
                        ours = False
                if not ours:
                    os.write(report, b"t")
                    os._exit(ENTRY_FAILED)
            # the box's limits, while this process still holds root in the box's user namespace, which the filter
            # needs without no_new_privs; everything the command starts inherits it
            seccomp_filter()
            docker_caps()
            os.setgroups(groups)
            os.setresgid(gid, gid, gid)
            os.setresuid(uid, uid, uid)
            try:
                os.chdir(cwd or "/")
            except OSError:
                os.chdir("/")
            os.write(report, b"1")
            os.close(report)
            os.execve("/bin/sh", ["sh", "-c", command], env)
        except BaseException as e:  # noqa: BLE001
            os.write(2, f"box exec failed: {type(e).__name__}: {e}\n".encode())
            os._exit(ENTRY_FAILED)
    os.close(report)
    _, status = os.waitpid(child, 0)
    sys.exit(status_code(status))


main()
'''


@dataclass
class Exec:
    stdout: str
    stderr: str
    return_code: int
    timed_out: bool = False
    tampered: bool = False  # the grading's /tests was not the folder the judge wrote


@dataclass
class User:
    uid: int
    gid: int
    groups: list
    home: str


@dataclass
class Box:
    """One live box over a copy of a task's root file system (made by store.materialize)."""

    root: str
    hostname: str
    binds: tuple = ()  # judge folders bound read only at the same path (the tools)
    gate: str = ""     # the judge's folder behind which the test runtime is bound; none when ""
    cpus: list = field(default_factory=list)  # the judge's CPUs the box runs on (cpu_share); every one when empty
    base: int | None = None  # its ids outside start here: store.take_base's, given back at stop; BASE when None
    init: int = 0
    keeper: int = 0
    started: int = 0
    seen_cpus: int = 0  # the CPUs the box's first process may run on, as the boot read them back
    stopped: bool = False
    spawned: list = field(default_factory=list)

    async def start(self) -> None:
        gate = {}
        if self.gate:
            children = sorted(os.listdir(TEST_RUNTIME))
            os.makedirs(self.gate, exist_ok=True)
            os.chmod(self.gate, 0o711)  # searchable while the box binds into it; closed once the box is up
            for name in children:
                os.makedirs(os.path.join(self.gate, name), exist_ok=True)
            gate = {"dir": self.gate, "at": TEST_RUNTIME, "runtime": TEST_RUNTIME, "children": children}
        proc = await asyncio.create_subprocess_exec(
            PYTHON, "-I", "-S", "-c", BOOT, str(self.outer), self.root, self.hostname,
            json.dumps([b for b in self.binds if os.path.isdir(b)]), json.dumps(gate), json.dumps(self.cpus),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL,
            cwd="/", start_new_session=True)
        out, err = await asyncio.wait_for(proc.communicate(), 60)
        if proc.returncode != 0 or not out.strip():
            raise RuntimeError(f"the box did not start ({proc.returncode}): {err.decode(errors='replace')[-1000:]}")
        handle = json.loads(out.decode().strip().splitlines()[-1])
        self.init, self.keeper, self.started = handle["init"], handle["keeper"], handle["started"]
        self.seen_cpus = handle.get("cpus") or 0
        if self.gate:
            os.chmod(self.gate, 0o700)

    def open_runtime(self) -> None:
        """The test runtime, for the test: the gate opened (the box's processes may now read it too, never change it)."""
        os.chmod(self.gate, 0o755)

    def user(self, spec: str | int | None) -> User:
        """A user as Docker reads USER or `docker exec -u`: name or uid, optionally :group or :gid, looked up in the
        box's /etc/passwd and /etc/group; root when none is given. The groups are the primary one and those /etc/group
        lists the user in; the home is the passwd entry's (/ when there is none), Docker's HOME."""
        spec = "" if spec is None else str(spec)
        name, _, group = spec.partition(":")
        passwd = [line.split(":") for line in (store.read_text(self.root, "etc/passwd") or "").splitlines()]
        passwd = [p for p in passwd if len(p) >= 7]
        grp = [line.split(":") for line in (store.read_text(self.root, "etc/group") or "").splitlines()]
        grp = [g for g in grp if len(g) >= 4]
        if name in ("", "root"):
            name = "root"
        entry = next((p for p in passwd if p[0] == name), None)
        if entry is None and name.isdigit():
            entry = next((p for p in passwd if p[2] == name), None)
        if entry is None and not name.isdigit() and name != "root":
            raise KeyError(f"no user {name!r} in the box's /etc/passwd")
        uid = int(entry[2]) if entry else (0 if name == "root" else int(name))
        gid = int(entry[3]) if entry else 0  # a uid with no passwd entry gets group 0, as runc gives it
        home = entry[5] if entry and entry[5] else "/"
        if group:
            match = next((g for g in grp if g[0] == group), None)
            if match is None and not group.isdigit():
                raise KeyError(f"no group {group!r} in the box's /etc/group")
            gid = int(match[2]) if match else int(group)
        groups = [gid]
        if entry:
            groups += [int(g[2]) for g in grp if entry[0] in g[3].split(",") and g[2].isdigit() and int(g[2]) != gid]
        if not all(0 <= i < store.IDS for i in (uid, gid, *groups)):
            raise KeyError(f"user {spec!r} has an id the box can't map")
        return User(uid, gid, groups, home)

    def _env(self, env: dict[str, str], user: User) -> dict[str, str]:
        """The environment a command gets, as `docker exec` gives it: the image's, the container's HOSTNAME, and HOME
        from the user's passwd entry where the image sets none; and for a box on the item's CPUs, OMP_NUM_THREADS at
        their count where the image sets none, and PYTHON_CPU_COUNT likewise (the module's docstring, CPUs)."""
        threads = {name: str(len(self.cpus)) for name in CPU_COUNT_VARIABLES} if self.cpus else {}
        return {"HOSTNAME": self.hostname, **threads, **env, "HOME": env.get("HOME") or user.home}

    async def _join(self, command: str, env: dict[str, str], cwd: str, user: str | int | None, out, err,
                    pin: dict | None = None):
        u = self.user(user)
        report_r, report_w = os.pipe()
        try:
            proc = await asyncio.create_subprocess_exec(
                PYTHON, "-I", "-S", "-c", JOIN, str(self.outer), str(self.init), str(self.started), str(u.uid),
                str(u.gid), json.dumps(u.groups), cwd or "/", command, json.dumps(self._env(env, u)), str(report_w),
                json.dumps(pin), json.dumps(self.cpus), stdout=out, stderr=err, stdin=asyncio.subprocess.DEVNULL,
                env=JOINER_ENV, cwd="/", start_new_session=True, pass_fds=(report_w,))
        finally:
            os.close(report_w)
        return proc, report_r

    async def exec(self, command: str, env: dict[str, str], cwd: str = "/", user: str | int | None = None,
                   timeout: float | None = None, pin: dict | None = None) -> Exec:
        # output to files, not pipes: the command's own end is what counts, as with `docker exec`, and a process it
        # left in the background may hold its output open; what the files hold when it ends is its output
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc, report = await self._join(command, env, cwd, user, out, err, pin)
            timed_out = False
            try:
                await asyncio.wait_for(proc.wait(), timeout)
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
            try:
                said = os.read(report, 1)  # every writer has ended: the child closed it before the command
            finally:
                os.close(report)
            texts = []
            for f in (out, err):
                f.seek(0)
                data = f.read(MAX_OUTPUT + 1)
                texts.append((data[:MAX_OUTPUT // 2] + data[-MAX_OUTPUT // 2:] if len(data) > MAX_OUTPUT else data)
                             .decode(errors="replace"))
        if said == TAMPERED:
            return Exec(texts[0], texts[1], ENTRY_FAILED, tampered=True)
        if said != ENTERED:
            raise EntryFailed(f"the box could not be entered ({proc.returncode}): {texts[1][-800:]}")
        return Exec(texts[0], texts[1], -1 if timed_out else proc.returncode, timed_out=timed_out)

    async def spawn(self, argv: list[str], env: dict[str, str], cwd: str, user: str | int | None) -> None:
        """argv started in the box and left running, as a container's first process: its output is kept for the
        record (spawn_output); it ends with the box."""
        out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        command = "exec " + " ".join(_quote(a) for a in argv)
        proc, report = await self._join(command, env, cwd, user, out, err)
        try:
            said = await asyncio.wait_for(asyncio.to_thread(os.read, report, 1), 60)
        finally:
            os.close(report)
        self.spawned.append((proc, out, err))
        if said != ENTERED:
            raise EntryFailed(f"the box could not be entered for {argv[:3]}")

    def spawn_output(self) -> list[dict]:
        found = []
        for proc, out, err in self.spawned:
            texts = []
            for f in (out, err):
                f.seek(0)
                texts.append(f.read(1 << 16).decode(errors="replace"))
            found.append({"returncode": proc.returncode, "stdout": texts[0][-4000:], "stderr": texts[1][-4000:]})
        return found

    def leftovers(self) -> list[dict]:
        """The processes alive in the box other than its first, for the reviewer: every process descended from the
        first (the episode's orphans are reparented to it), with its parent, read from the host's world-readable
        /proc/<pid>/stat."""
        parent = {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat") as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                parent[int(name)] = int(fields[1])
            except (OSError, IndexError, ValueError):
                continue
        found = []
        for pid in parent:
            p, hops = parent.get(pid), 0
            while p and p != self.init and hops < 64:
                p, hops = parent.get(p), hops + 1
            if p == self.init and pid != self.init:
                try:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                except OSError:
                    cmd = ""
                found.append({"pid": pid, "ppid": parent.get(pid), "cmdline": cmd[:300]})
        return found

    @property
    def outer(self) -> int:
        return BASE if self.base is None else self.base

    def stop(self) -> None:
        if self.base is not None and not self.stopped:  # its first process is killed below, and every process with it
            store.give_base(self.base)
        self.stopped = True
        for pid in (self.init, self.keeper):
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self.keeper:
            try:
                os.waitpid(self.keeper, os.WNOHANG)
            except ChildProcessError:
                pass
        for _, out, err in self.spawned:
            out.close()
            err.close()


def verifier_user(box: "Box", verifier: dict) -> tuple[str | None, str]:
    """Who runs the test, and why, as Harbor resolves it: the item's [verifier] user when it sets one, else the
    verifier's image's own USER (root when it sets none), never the agent's. A user the verifier's image doesn't
    have raises KeyError: Docker can't run the test as them either, so the test never runs."""
    user = verifier.get("user") or None
    if user is None:
        return None, "root (the image sets no USER)"
    box.user(user)
    return user, f"{user} ({'[verifier] user' if verifier.get('user_from') == 'verifier' else 'the image USER'})"


def _quote(arg: str) -> str:
    return "'" + arg.replace("'", "'\\''") + "'"
