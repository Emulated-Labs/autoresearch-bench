#!/bin/bash
# Reference: derives every field of /app/answer.json from the repository with the Go tool and the file system.
set -euo pipefail
export GOSUMDB=off GOTOOLCHAIN=local GOPROXY=file:///app/proxy
python3 - <<'PY'
import hashlib, json, os, re, shutil, subprocess, tempfile

REPO = "/app/repo"
INGEST = "example.com/evtflow/ingest"
TARGET = INGEST + "/cmd/ingestd"

def run(args, cwd, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(args, cwd=cwd, env=e, check=True, capture_output=True, text=True).stdout

# production tags: the release target of the ingest Makefile
mk = open(f"{REPO}/ingest/Makefile").read()
tags = sorted(re.search(r"^TAGS\s*\?=\s*(.+)$", mk, re.M).group(1).split())

FMT = "{{if not .Standard}}{{if .Module}}{{.ImportPath}}\t{{.Module.Path}}\t{{.Module.Version}}{{end}}{{end}}"

def closure(cwd, tg, env):
    out = run(["go", "list", "-deps", "-tags", ",".join(tg), "-f", FMT, TARGET], cwd, env)
    pk, mods = [], {}
    for line in out.splitlines():
        if not line:
            continue
        ip, mp, mv = line.split("\t")
        pk.append(ip)
        mods[mp] = mv or "local"
    return sorted(set(pk)), dict(sorted(mods.items()))

ws_p, ws_m = closure(REPO, tags, {})
tmp = tempfile.mkdtemp()
cons = os.path.join(tmp, "consumer")
os.makedirs(cons)
open(f"{cons}/go.mod", "w").write(f"module consumer\n\ngo 1.23\n\nrequire {INGEST} v0.8.0\n")
cenv = {"GOWORK": "off", "GOFLAGS": "-mod=mod", "GOMODCACHE": os.path.join(tmp, "mod")}
c_p, c_m = closure(cons, tags, cenv)
c0_p, _ = closure(cons, [], cenv)
tag_only = sorted(set(c_p) - set(c0_p))

# workspace directories of the modules
ws_dirs = {}
for d in re.findall(r"^\s*(\./\S+)\s*$", open(f"{REPO}/go.work").read(), re.M):
    for l in open(f"{REPO}/{d}/go.mod"):
        if l.startswith("module "):
            ws_dirs[l.split()[1]] = os.path.normpath(f"{REPO}/{d}")

# the replace directive that points a workspace module somewhere else, in ingest/go.mod
gomod = f"{REPO}/ingest/go.mod"
fault, fixed = None, []
for n, line in enumerate(open(gomod).read().splitlines(), 1):
    m = re.match(r"^\s*(?:replace\s+)?(\S+)(?:\s+(v\S+))?\s*=>\s*(\S+)\s*$", line)
    if not m or not m.group(3).startswith("."):
        fixed.append(line)
        continue
    mod, ver, tgt = m.groups()
    d = os.path.normpath(os.path.join(REPO, "ingest", tgt))
    if mod in ws_dirs and ws_dirs[mod] != d:
        fault = {"file": "ingest/go.mod", "line": n, "module": mod, "target": tgt}
        rel = os.path.relpath(ws_dirs[mod], f"{REPO}/ingest")
        line = line.replace(tgt, rel)
    fixed.append(line)
assert fault

# intended vendor tree
work = os.path.join(tmp, "repo")
shutil.copytree(REPO, work, symlinks=True)
shutil.rmtree(f"{work}/ingest/vendor")
open(f"{work}/ingest/go.mod", "w").write("\n".join(fixed) + "\n")
run(["go", "mod", "vendor"], f"{work}/ingest", {"GOWORK": "off", "GOFLAGS": "-mod=mod", "GOMODCACHE": os.path.join(tmp, "mod")})

def modules(vendor):
    out = []
    for l in open(f"{vendor}/modules.txt").read().splitlines():
        f = l.split()
        if len(f) >= 3 and f[0] == "#" and f[2] != "=>":
            out.append(f[1])
    return out

def digests(vendor, mods):
    res = {}
    for m in mods:
        base = os.path.join(vendor, m)
        inner = [os.path.join(vendor, o) for o in mods if o != m and o.startswith(m + "/")]
        lines = []
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if os.path.join(dp, d) not in inner]
            for f in fn:
                p = os.path.join(dp, f)
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                lines.append((os.path.relpath(p, base), h))
        lines.sort(key=lambda x: x[0].encode())
        res[m] = hashlib.sha256("".join(f"{r}\t{h}\n" for r, h in lines).encode()).hexdigest()
    return res

mods_i = modules(f"{work}/ingest/vendor")
want = digests(f"{work}/ingest/vendor", mods_i)
have = digests(f"{REPO}/ingest/vendor", mods_i)
mismatch = sorted(m for m in mods_i if want[m] != have[m])

ans = {
    "tags": tags,
    "workspace": {"modules": ws_m, "packages": ws_p},
    "consumer": {"modules": c_m, "packages": c_p},
    "tag_only_packages": tag_only,
    "replace_fault": fault,
    "vendor_mismatch": mismatch,
    "vendor_digests": dict(sorted(want.items())),
}
with open("/app/answer.json", "w") as f:
    json.dump(ans, f, indent=1)
    f.write("\n")
shutil.rmtree(tmp, ignore_errors=True)
PY
