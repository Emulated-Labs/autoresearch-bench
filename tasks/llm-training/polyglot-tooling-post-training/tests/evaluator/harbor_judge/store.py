"""One Harbor item's root file system, copied out of the judge image's store with the image's ownership, and the judge's
reads and writes inside a copy a box may be running in.

The store (PTB_ITEM_STORE, which the judge image's config sets, else TW_STORE, else
/opt/terminalworld/store): manifests/<id>.jsonl.gz names every entry of
the item's built image ({"p", "t": d|f|l, "m", "mt", "u", "g", and for a file "s", "h", "k", "o"; for a link "l"}); a
file's bytes are at offset "o" of pack-"k". Devices, fifos and sockets are not in it, and a hard link is a file of its
own. An item whose verifier runs in an image of its own (a separate verifier with tests/Dockerfile) has that image's
file system under <id>@verifier.

A copy's ids are the box's (box.py): an id n inside is base + n outside, for n below 65536, so the copy's owners are the
image's own as the box sees them. Each box in flight has a base of its own (take_base: BASE, BASE + 65536, ...), so no
two share a host id: a process limit an item puts on its user (RLIMIT_NPROC, which some sandbox runtimes count per host
id across user namespaces) is that box's alone, as in a container of its own. An id the box can't map (65536 or more)
becomes 65534, nobody, inside. Each entry gets its owner first and its mode after, so a set-user-ID or set-group-ID bit
the image has (sudo's) is kept: a chown clears them. Docker's /etc/hosts and /etc/hostname, which `docker run` writes
and an image does not carry, are written as root inside.

Once a box runs over the copy, the box's processes may change any of it while the judge works there (in-place grading
leaves the episode's processes running). So the judge never follows a path the box controls: open_beneath walks from
the copy's root one component at a time with O_NOFOLLOW, and write_tests makes /tests afresh as the judge's own root
(an id the box can't map: the box can neither change the files nor add any) and returns its inode, which the grading
command checks before it runs. collect copies a separate verifier's artifacts out of the agent's copy the same way,
once its box has stopped, and place puts them into the verifier's copy before that box starts, as Harbor uploads them.
"""
from __future__ import annotations

import base64
import errno
import gzip
import hashlib
import json
import os
import secrets
import shutil
import stat
import time

STORE = os.environ.get("PTB_ITEM_STORE") or os.environ.get("TW_STORE", "/opt/terminalworld/store")
BASE = int(os.environ.get("TW_ID_BASE", "100000"))
IDS = 65536
NOBODY = 65534
HOSTS = ("127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\nfe00::0\tip6-localnet\n"
         "ff00::0\tip6-mcastprefix\nff02::1\tip6-allnodes\nff02::2\tip6-allrouters\n127.0.1.1\t{hostname}\n")


def entries(iid: str):
    with gzip.open(os.path.join(STORE, "manifests", iid + ".jsonl.gz"), "rt") as f:
        for line in f:
            yield json.loads(line)


_TAKEN: set[int] = set()


def take_base() -> int:
    """A host id range for a box, the lowest no box in flight has (BASE + k * 65536); give_base frees it."""
    k = 0
    while k in _TAKEN:
        k += 1
    _TAKEN.add(k)
    return BASE + k * IDS


def give_base(base: int) -> None:
    _TAKEN.discard((base - BASE) // IDS)


def outside(n: int, base: int = BASE) -> int:
    """The host id of id n inside a box whose ids start at base outside."""
    return base + (n if 0 <= n < IDS else NOBODY)


def materialize(iid: str, root: str, hostname: str, base: int = BASE) -> dict:
    """The task's root file system at root (made afresh), owned as in the image, with Docker's hosts and hostname."""
    started = time.time()
    if os.path.lexists(root):
        shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.dirname(root), exist_ok=True)
    os.mkdir(root, 0o755)
    os.chown(root, outside(0, base), outside(0, base))
    packs, dirs = {}, []
    n = size = foreign = 0
    for e in entries(iid):
        path = os.path.join(root, e["p"])
        t, uid, gid = e["t"], e.get("u", 0), e.get("g", 0)
        foreign += not (0 <= uid < IDS and 0 <= gid < IDS)
        if t == "d":
            os.makedirs(path, exist_ok=True)
            dirs.append(e)
        elif t == "l":
            os.symlink(e["l"], path)
        elif t == "f":
            k = e["k"]
            if k not in packs:
                packs[k] = open(os.path.join(STORE, f"pack-{k:02d}.bin"), "rb")
            src = packs[k]
            src.seek(e["o"])
            left = e["s"]
            with open(path, "wb") as dst:
                while left:
                    chunk = src.read(min(left, 1 << 20))
                    if not chunk:
                        raise OSError(errno.EIO, f"{iid}: {e['p']} runs past the end of pack {k}")
                    dst.write(chunk)
                    left -= len(chunk)
            n, size = n + 1, size + e["s"]
        else:
            continue
        os.lchown(path, outside(uid, base), outside(gid, base))
        if t == "f":
            os.chmod(path, e["m"])
            os.utime(path, ns=(e["mt"], e["mt"]))
    for e in reversed(dirs):  # deepest first, so a parent's mode and mtime come after its children are written
        path = os.path.join(root, e["p"])
        os.chmod(path, e["m"])
        os.utime(path, ns=(e["mt"], e["mt"]))
    for f in packs.values():
        f.close()
    for name, text in zip(WRITTEN, (HOSTS.format(hostname=hostname), hostname + "\n")):
        path = os.path.join(root, name)
        if os.path.lexists(path):
            os.remove(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        os.chown(path, outside(0, base), outside(0, base))
        os.chmod(path, 0o644)
    return {"files": n, "bytes": size, "foreign_ids": foreign, "seconds": round(time.time() - started, 1)}


WRITTEN = ("etc/hosts", "etc/hostname")  # materialize's own, in place of the image's


def verify(iid: str, root: str, base: int = BASE) -> int:
    """Re-hash the copy against the manifest: the count of files whose bytes, mode or owner differ (less the two files
    materialize writes itself)."""
    bad = 0
    for e in entries(iid):
        if e["t"] != "f" or e["p"] in WRITTEN:
            continue
        path = os.path.join(root, e["p"])
        try:
            st = os.lstat(path)
            owner = (outside(e.get("u", 0), base), outside(e.get("g", 0), base))
            if ((st.st_mode & 0o7777) != e["m"] or (st.st_uid, st.st_gid) != owner
                    or hashlib.sha256(open(path, "rb").read()).hexdigest() != e["h"]):
                bad += 1
        except OSError:
            bad += 1
    return bad


def remove(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


def open_beneath(root: str, relpath: str, flags: int = os.O_RDONLY) -> int:
    """A descriptor for relpath under root, every component opened with O_NOFOLLOW from the one before: a link the box
    left anywhere on the way is refused (ELOOP or ENOTDIR), never followed out of the copy."""
    parts = [p for p in relpath.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise OSError(errno.EINVAL, f"{relpath}: no .. in a path under the copy")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = nxt
        if not parts:
            return os.dup(fd)
        return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
    finally:
        os.close(fd)


def read_text(root: str, relpath: str, limit: int = 1 << 20) -> str | None:
    """A regular file of the copy, read through open_beneath; None where there is none, or something else is there."""
    try:
        fd = open_beneath(root, relpath)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        return f.read(limit).decode("utf-8", errors="replace")


def write_tests(root: str, files: dict[str, str]) -> int:
    """/tests afresh in the copy, as Harbor copies the task's tests/ in before the test (write_folder). Returns the
    folder's inode, which the grading command checks (box.py, JOIN) before it runs."""
    return write_folder(root, "tests", files)


def write_folder(root: str, folder: str, files: dict[str, str]) -> int:
    """/<folder> afresh in the copy: whatever is there is moved aside and removed, then the folder and the files are
    made as the judge's own root (an id the box can't map: it can't change them or add to them, and reads them as
    others), all through descriptors from the copy's root. Returns the folder's inode."""
    rootfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        try:
            aside = f".tw-{folder}-old-{secrets.token_hex(6)}"
            os.rename(folder, aside, src_dir_fd=rootfd, dst_dir_fd=rootfd)
        except FileNotFoundError:
            aside = None
        if aside:
            _remove_beneath(rootfd, aside)
        os.mkdir(folder, 0o755, dir_fd=rootfd)
        testsfd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=rootfd)
        try:
            st = os.fstat(testsfd)
            if st.st_uid != os.geteuid():
                raise OSError(errno.EEXIST, f"/{folder} was made by someone else in the meantime")
            os.fchmod(testsfd, 0o755)
            for name, text in sorted(files.items()):
                *folders, base = name.split("/")
                fd = os.dup(testsfd)
                for folder in folders:
                    try:
                        os.mkdir(folder, 0o755, dir_fd=fd)
                    except FileExistsError:
                        pass
                    nxt = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
                    os.close(fd)
                    fd = nxt
                mode = 0o755 if base.endswith(".sh") else 0o644
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
                out = os.open(base, flags, mode, dir_fd=fd)
                os.close(fd)
                with os.fdopen(out, "wb") as f:
                    f.write(file_bytes(text))
            return st.st_ino
        finally:
            os.close(testsfd)
    finally:
        os.close(rootfd)


def _remove_beneath(dirfd: int, name: str) -> None:
    """Remove name under dirfd, never following a link (shutil.rmtree's descriptor walk); what the box keeps changing
    in the meantime may stay, out of the way under its new name."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dirfd)
    except OSError:
        try:
            os.unlink(name, dir_fd=dirfd)
        except OSError:
            pass
        return
    os.close(fd)
    shutil.rmtree(name, ignore_errors=True, dir_fd=dirfd)


REWARD_FILES = ("logs/verifier/reward.json", "logs/verifier/reward.txt")


def reward_of(root: str) -> tuple[float | None, str]:
    """The reward Harbor reads (verifier.py) from a copy: reward.json's, else reward.txt's, finite numbers only.
    reward.json's is its "reward" (a lone value of any name stands for it); None, with why, when there is none."""
    text = read_text(root, REWARD_FILES[0], 1 << 16)
    if text is not None:
        try:
            value = json.loads(text)
        except ValueError:
            return None, "reward.json isn't JSON"
        if isinstance(value, dict):
            value = value.get("reward", next(iter(value.values())) if len(value) == 1 else None)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
            return None, f"reward.json has no finite reward: {text[:200]}"
        return float(value), "reward.json"
    text = read_text(root, REWARD_FILES[1], 1 << 16)
    if text is None:
        return None, "no reward file"
    try:
        value = float(text.strip())
    except ValueError:
        return None, f"reward.txt isn't a number: {text[:200]}"
    return (value, "reward.txt") if value == value and abs(value) != float("inf") else (None, "reward.txt isn't finite")


def file_bytes(value) -> bytes:
    """A file of the truth's answers: text, or {"base64": ...} for one that isn't UTF-8."""
    return base64.b64decode(value["base64"]) if isinstance(value, dict) else value.encode()


ARTIFACT_LIMIT = 4 << 30  # what collect copies at most, every artifact together


def collect(root: str, paths: list[str], into: str) -> list[dict]:
    """A separate verifier's artifacts (task.toml artifacts: absolute paths in the agent's environment), copied out of
    the agent's copy into the judge's own folder into/<n>, as Harbor's artifact handler copies them: every component
    opened with O_NOFOLLOW from the copy's root, regular files and folders only (a link, a device or a fifo is left
    out, as tarfile's data filter leaves them), and the set-user-ID, set-group-ID and sticky bits cleared. A path the
    copy doesn't have is left out, as Harbor leaves it. Returns one record a path: whether it was copied, and how."""
    found, total = [], 0
    for n, path in enumerate(paths):
        rec = {"path": path, "copied": False}
        found.append(rec)
        try:
            fd = open_beneath(root, path.lstrip("/"), os.O_RDONLY | os.O_NONBLOCK)
        except OSError as error:
            rec["error"] = os.strerror(error.errno) if error.errno else str(error)
            continue
        dst = os.path.join(into, str(n))
        try:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode):
                total += _copy_fd(fd, dst, st, total)
                rec.update(copied=True, kind="file")
            elif stat.S_ISDIR(st.st_mode):
                os.makedirs(dst, mode=0o755)
                left_out = 0
                for top, dirs, files, dirfd in os.fwalk(".", dir_fd=fd, follow_symlinks=False):
                    for name in dirs:
                        os.makedirs(os.path.join(dst, top, name), mode=0o755, exist_ok=True)
                    for name in files:
                        try:
                            ffd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dirfd)
                        except OSError:  # a link (fwalk lists a link to a folder with the files)
                            left_out += 1
                            continue
                        try:
                            fst = os.fstat(ffd)
                            if stat.S_ISREG(fst.st_mode):
                                total += _copy_fd(ffd, os.path.join(dst, top, name), fst, total)
                            else:
                                left_out += 1
                        finally:
                            os.close(ffd)
                rec.update(copied=True, kind="folder", left_out=left_out)
            else:
                rec["error"] = "not a file or a folder"
        except OSError as error:
            rec["error"] = f"{type(error).__name__}: {error}"[:300]
        finally:
            os.close(fd)
    return found


def _copy_fd(fd: int, dst: str, st, total: int) -> int:
    if total + st.st_size > ARTIFACT_LIMIT:
        raise OSError(errno.EFBIG, f"the artifacts are past {ARTIFACT_LIMIT >> 30} GiB together")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with os.fdopen(os.dup(fd), "rb") as src, open(dst, "wb") as out:
        src.seek(0)
        shutil.copyfileobj(src, out, 1 << 20)
    os.chmod(dst, st.st_mode & 0o777)
    return st.st_size


def place(root: str, collected: list[dict], staged: str, base: int = BASE) -> None:
    """collect's copies put at their own paths in the verifier's copy before its box starts, as Harbor uploads them:
    owned by root inside, the parents made as needed, and an artifact in place of whatever the verifier's image has at
    its path."""
    for n, rec in enumerate(collected):
        if not rec.get("copied"):
            continue
        rel = rec["path"].strip("/")
        parts = rel.split("/")
        for i in range(1, len(parts)):
            parent = os.path.join(root, *parts[:i])
            if os.path.islink(parent) or (os.path.lexists(parent) and not os.path.isdir(parent)):
                os.remove(parent)
            if not os.path.isdir(parent):
                os.mkdir(parent, 0o755)
                os.chown(parent, outside(0, base), outside(0, base))
        dst, src = os.path.join(root, rel), os.path.join(staged, str(n))
        if os.path.isdir(dst) and not os.path.islink(dst):
            remove(dst)
        elif os.path.lexists(dst):
            os.remove(dst)
        if rec["kind"] == "file":
            shutil.copy2(src, dst)
            os.chown(dst, outside(0, base), outside(0, base))
            continue
        shutil.copytree(src, dst, symlinks=False)
        os.chown(dst, outside(0, base), outside(0, base))
        for top, dirs, files in os.walk(dst):
            for name in dirs + files:
                os.chown(os.path.join(top, name), outside(0, base), outside(0, base))
