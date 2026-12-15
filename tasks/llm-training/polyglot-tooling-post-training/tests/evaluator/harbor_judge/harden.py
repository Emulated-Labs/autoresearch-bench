"""The sandbox's last step before a task's commands run in it: the limits Docker's defaults put on every
container, which the judge's own container gives up so that it can build sandboxes (seccomp, AppArmor and system paths
unconfined). Its text is put in front of box.py's BOOT and JOIN (they run as `python -I -S -c TEXT`), so it uses the
standard library only, and the functions run in the sandbox's own processes:

- mask_proc(), in the sandbox's first process once its /proc and /sys are mounted and it has pivoted into the copy:
  /proc/sys and the other paths Docker makes read only are bound read only, and the paths Docker masks are covered
  (/dev/null over a file, an empty read-only tmpfs over a folder). Paths a kernel doesn't have are skipped.
- seccomp_filter(), in every process that runs a task's commands, after it entered the sandbox's namespaces and before
  it gives up root: a seccomp filter, inherited by everything the commands start, that refuses (EPERM) new namespaces
  (unshare, setns, clone with a namespace flag), every mount call, keyrings, bpf, perf events, io_uring, userfaultfd,
  file handles, kexec and kernel modules, and netlink sockets to netfilter (nf_tables). clone3 gets ENOSYS: its flags
  sit in memory a filter can't read, and libc then falls back to clone. A call from another architecture (32-bit or
  x32) gets ENOSYS. The filter doesn't set no_new_privs, which Docker leaves off, so sudo and other set-user-ID programs
  work as in a container, unless the venue set it on the judge already (the report's no_new_privs says so), since a box
  inherits it and nothing can clear it; the kernel allows the filter without it because the caller holds CAP_SYS_ADMIN
  in the sandbox's user namespace.

The upstream benchmarks run each task in a Docker container under those defaults, where all of these calls fail too.
x86-64 only: the judge refuses to build a sandbox on another architecture rather than run it unfiltered."""
import ctypes
import ctypes.util
import os
import platform

_LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_MS_RDONLY, _MS_NOSUID, _MS_NODEV, _MS_NOEXEC, _MS_REMOUNT, _MS_BIND, _MS_REC = 1, 2, 4, 8, 32, 4096, 16384
# Docker's defaults (moby oci/defaults.go): read only, and masked
PROC_READ_ONLY = ("/proc/bus", "/proc/fs", "/proc/irq", "/proc/sys", "/proc/sysrq-trigger")
MASKED = ("/proc/asound", "/proc/acpi", "/proc/kcore", "/proc/keys", "/proc/latency_stats",
          "/proc/timer_list", "/proc/timer_stats", "/proc/sched_debug", "/proc/scsi", "/sys/firmware",
          "/sys/devices/virtual/powercap")

# x86-64 system call numbers
DENIED = {
    "unshare": 272, "setns": 308, "mount": 165, "umount2": 166, "pivot_root": 155, "open_tree": 428,
    "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442,
    "add_key": 248, "request_key": 249, "keyctl": 250, "bpf": 321, "perf_event_open": 298, "io_uring_setup": 425,
    "io_uring_enter": 426, "io_uring_register": 427, "userfaultfd": 323, "name_to_handle_at": 303,
    "open_by_handle_at": 304, "kexec_load": 246, "kexec_file_load": 320, "init_module": 175, "finit_module": 313,
    "delete_module": 176,
}
SYS_CLONE, SYS_CLONE3, SYS_SOCKET = 56, 435, 41
# CLONE_NEWNS, NEWCGROUP, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET
NAMESPACE_FLAGS = 0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000 | 0x40000000
AF_NETLINK, NETLINK_NETFILTER = 16, 12
AUDIT_ARCH_X86_64, X32_BIT = 0xC000003E, 0x40000000
EPERM, ENOSYS = 1, 38


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _fail(what):
    error = ctypes.get_errno()
    raise OSError(error, f"{what}: {os.strerror(error)}")


def _mount(source, target, fstype, flags, data=None):
    enc = lambda s: s.encode() if isinstance(s, str) else s  # noqa: E731
    if _LIBC.mount(enc(source), enc(target), enc(fstype), ctypes.c_ulong(flags), enc(data)) != 0:
        _fail(f"mount {source} {target}")


def mask_proc():
    for path in PROC_READ_ONLY:
        if not os.path.exists(path):
            continue
        _mount(path, path, None, _MS_BIND | _MS_REC)
        for extra in (_MS_NOSUID | _MS_NODEV | _MS_NOEXEC, _MS_NOSUID | _MS_NODEV, 0):
            try:
                _mount(None, path, None, _MS_REMOUNT | _MS_BIND | _MS_RDONLY | extra)
                break
            except OSError:
                continue
        else:
            _fail(f"read-only remount of {path}")
    for path in MASKED:
        if os.path.isdir(path):
            _mount("tmpfs", path, "tmpfs", _MS_RDONLY | _MS_NOSUID | _MS_NODEV | _MS_NOEXEC)
        elif os.path.exists(path):
            _mount("/dev/null", path, None, _MS_BIND)


def program():
    """The filter as (code, jt, jf, k) instructions over struct seccomp_data (nr at 0, arch at 4, args from 16)."""
    ld, jeq, jset, ret = 0x20, 0x15, 0x45, 0x06  # BPF_LD|W|ABS, BPF_JMP|JEQ|K, BPF_JMP|JSET|K, BPF_RET|K
    allow, errno = 0x7FFF0000, 0x00050000
    prog = [(ld, 0, 0, 4), (jeq, 1, 0, AUDIT_ARCH_X86_64), (ret, 0, 0, errno | ENOSYS),
            (ld, 0, 0, 0), (jset, 0, 1, X32_BIT), (ret, 0, 0, errno | ENOSYS)]
    for nr in DENIED.values():
        prog += [(jeq, 0, 1, nr), (ret, 0, 0, errno | EPERM)]
    prog += [(jeq, 0, 1, SYS_CLONE3), (ret, 0, 0, errno | ENOSYS)]
    prog += [(jeq, 0, 4, SYS_CLONE), (ld, 0, 0, 16), (jset, 0, 1, NAMESPACE_FLAGS), (ret, 0, 0, errno | EPERM),
             (ret, 0, 0, allow)]
    prog += [(jeq, 0, 6, SYS_SOCKET), (ld, 0, 0, 16), (jeq, 0, 3, AF_NETLINK), (ld, 0, 0, 32),
             (jeq, 0, 1, NETLINK_NETFILTER), (ret, 0, 0, errno | EPERM), (ret, 0, 0, allow)]
    prog += [(ret, 0, 0, allow)]
    return prog


def seccomp_filter():
    if platform.machine() != "x86_64":
        raise OSError(ENOSYS, f"the sandbox's seccomp filter is written for x86-64, not {platform.machine()}")
    prog = program()
    instructions = (_SockFilter * len(prog))(*(_SockFilter(*i) for i in prog))
    fprog = _SockFprog(len(prog), instructions)
    PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 22, 2
    if _LIBC.prctl(PR_SET_SECCOMP, ctypes.c_ulong(SECCOMP_MODE_FILTER), ctypes.byref(fprog), ctypes.c_ulong(0),
                   ctypes.c_ulong(0)) != 0:
        _fail("seccomp filter")
