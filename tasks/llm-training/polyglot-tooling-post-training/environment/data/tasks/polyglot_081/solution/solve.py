#!/usr/bin/env python3
"""Reference: apply the cutover rules to a scratch copy of the repo, let pnpm resolve and pack, derive answer.json."""
import json, os, re, shutil, subprocess, sys, tarfile, glob
import yaml

SRC, OUT = sys.argv[1], sys.argv[2]
WORK = "/tmp/ref-work"
PLATFORMS = {"linux-x64": ("linux", "x64"), "darwin-arm64": ("darwin", "arm64"), "win32-x64": ("win32", "x64")}

def sh(cmd, cwd=WORK, **kw):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr); raise SystemExit("failed: " + " ".join(cmd))
    return r.stdout

shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("node_modules", ".git"), symlinks=True)

# ---- discover projects
ws = yaml.safe_load(open(f"{WORK}/pnpm-workspace.yaml"))
dirs = ["."]
for pat in ws["packages"]:
    base = pat[:-2]
    for d in sorted(os.listdir(f"{WORK}/{base}")):
        if os.path.isfile(f"{WORK}/{base}/{d}/package.json"): dirs.append(f"{base}/{d}")
mans = {d: json.load(open(f"{WORK}/{d}/package.json")) for d in dirs}
names = {m["name"]: d for d, m in mans.items() if d != "."}

# ---- rule 1: settings
root = mans["."]
pf = root.pop("pnpm", {})
for key, val in pf.items():
    cur = ws.get(key)
    if isinstance(val, dict):
        merged = dict(val); merged.update(cur or {}); ws[key] = merged
    elif cur is None:
        ws[key] = val
if os.path.exists(f"{WORK}/.npmrc"): os.remove(f"{WORK}/.npmrc")
yaml.safe_dump(ws, open(f"{WORK}/pnpm-workspace.yaml", "w"), sort_keys=False)
if os.path.exists(f"{WORK}/pnpm-lock.yaml"): os.remove(f"{WORK}/pnpm-lock.yaml")

# ---- rules 2 and 3: specifiers
def satisfies(ver, rng):
    out = subprocess.run(["node", "-e", "process.stdout.write(String(require(process.argv[1]).satisfies(process.argv[2], process.argv[3])))", SEMVER, ver, rng], capture_output=True, text=True)
    return out.stdout == "true"
# semver comes from the pnpm-bundled copy via a tiny helper install in /tmp
SEMVER = None
def find_semver():
    for c in glob.glob("/opt/pnpm-store/**/semver", recursive=True): pass
    return None

catalogs = {"default": ws.get("catalog", {}) or {}}
catalogs.update({k: v for k, v in (ws.get("catalogs") or {}).items()})

# bootstrap semver: install once with a temp project against the offline store
BOOT = "/tmp/ref-boot"
shutil.rmtree(BOOT, ignore_errors=True); os.makedirs(BOOT)
json.dump({"name": "boot", "version": "0.0.0", "dependencies": {"semver": "7.6.3"}}, open(f"{BOOT}/package.json", "w"))
sh(["pnpm", "install", "--ignore-scripts"], cwd=BOOT)
SEMVER = f"{BOOT}/node_modules/semver"

for d, m in mans.items():
    for sec in ("dependencies", "devDependencies", "optionalDependencies"):
        for n, spec in list(m.get(sec, {}).items()):
            if n in names:
                tgt = mans[names[n]]
                if spec.startswith("workspace:"): continue
                if spec.startswith("file:") or spec.startswith("link:"): new = "workspace:*"
                elif satisfies(tgt["version"], spec): new = "workspace:" + spec
                else: new = "workspace:^"
                m[sec][n] = new
            elif not spec.startswith("catalog:"):
                if spec == catalogs["default"].get(n): m[sec][n] = "catalog:"
                else:
                    for cn, c in catalogs.items():
                        if cn != "default" and c.get(n) == spec: m[sec][n] = "catalog:" + cn; break
    json.dump(m, open(f"{WORK}/{d}/package.json", "w"), indent=2); open(f"{WORK}/{d}/package.json", "a").write("\n")

# ---- install / lockfile
sh(["pnpm", "install", "--lockfile-only"])
sh(["pnpm", "install", "--frozen-lockfile", "--ignore-scripts"])
lock = yaml.safe_load(open(f"{WORK}/pnpm-lock.yaml"))

answer = {}
imp = {}
for path, e in lock["importers"].items():
    imp[path] = {sec: {n: {"specifier": v["specifier"], "version": str(v["version"])} for n, v in e[sec].items()}
                 for sec in ("dependencies", "devDependencies", "optionalDependencies") if e.get(sec)}
answer["importers"] = imp

# peer contexts
groups = {}
for key in lock["snapshots"]:
    base = key.split("(")[0]
    groups.setdefault(base, []).append(key)
answer["peer_contexts"] = {b: sorted(ks) for b, ks in sorted(groups.items()) if any("(" in k for k in ks)}

# optional / platform-constrained packages per importer
def base(k): return k.split("(")[0]
def closure(roots):
    seen, stack = set(), list(roots)
    while stack:
        k = stack.pop()
        if k in seen: continue
        seen.add(k)
        snap = lock["snapshots"].get(k) or {}
        for sec in ("dependencies", "optionalDependencies"):
            for n, v in (snap.get(sec) or {}).items():
                stack.append(f"{n}@{v}")
    return seen
def matches(spec, val):
    if not spec: return True
    neg = [s[1:] for s in spec if s.startswith("!")]
    pos = [s for s in spec if not s.startswith("!")]
    return val not in neg and (not pos or val in pos)
opt = {}
for path, e in lock["importers"].items():
    roots = []
    for sec in ("dependencies", "devDependencies", "optionalDependencies"):
        for n, v in (e.get(sec) or {}).items():
            if not str(v["version"]).startswith("link:"): roots.append(f"{n}@{v['version']}")
    cl = {base(k) for k in closure(roots)}
    cons = {k: lock["packages"][k] for k in cl if k in lock["packages"] and (lock["packages"][k].get("os") or lock["packages"][k].get("cpu"))}
    if not cons: continue
    opt[path] = {pl: sorted(k for k, p in cons.items() if matches(p.get("os"), o) and matches(p.get("cpu"), c)) for pl, (o, c) in PLATFORMS.items()}
answer["optional_by_platform"] = opt

# build layers
edges = {p: set() for p in lock["importers"] if p != "."}
for p, e in lock["importers"].items():
    if p == ".": continue
    for sec in ("dependencies", "devDependencies", "optionalDependencies"):
        for n, v in (e.get(sec) or {}).items():
            if str(v["version"]).startswith("link:"):
                t = os.path.normpath(os.path.join(p, str(v["version"])[5:]))
                if t != ".": edges[p].add(t)
    for f in glob.glob(f"{WORK}/{p}/src/gen/*.ts"):
        mo = re.search(r"@generated by (\S+)", open(f).readline())
        if mo and mo.group(1) in names and names[mo.group(1)] != p: edges[p].add(names[mo.group(1)])
layer = {}
def L(p, stack=()):
    if p in layer: return layer[p]
    assert p not in stack, "cycle"
    layer[p] = 0 if not edges[p] else 1 + max(L(q, stack + (p,)) for q in edges[p])
    return layer[p]
for p in edges: L(p)
answer["build_layers"] = [sorted(p for p in layer if layer[p] == i) for i in range(max(layer.values()) + 1)]

# tarballs
tar = {}
PACK = "/tmp/ref-pack"; shutil.rmtree(PACK, ignore_errors=True); os.makedirs(PACK)
for d, m in mans.items():
    if d == "." or m.get("private"): continue
    sh(["pnpm", "pack", "--pack-destination", PACK], cwd=f"{WORK}/{d}")
for f in sorted(glob.glob(PACK + "/*.tgz")):
    with tarfile.open(f) as t:
        pj = json.load(t.extractfile("package/package.json"))
    keys = ["version", "main", "module", "types", "exports", "bin", "dependencies", "devDependencies", "optionalDependencies", "peerDependencies", "peerDependenciesMeta"]
    tar[pj["name"]] = {k: pj[k] for k in keys if k in pj}
answer["tarballs"] = tar

# consumers
def rel_meta(name, ver):
    if ver == tar.get(name, {}).get("version"): return tar[name]
    short = name.split("/")[1]
    f = f"{WORK}/releases/tracelit-{short}-{ver}.tgz"
    if not os.path.exists(f): return None
    with tarfile.open(f) as t: return json.load(t.extractfile("package/package.json"))
cons = {}
for cdir in sorted(glob.glob(f"{WORK}/consumers/*/package.json")):
    cp = json.load(open(cdir)); deps = cp.get("dependencies", {})
    problems, seen, stack = set(), set(), [(n, v) for n, v in deps.items() if n.startswith("@tracelit/")]
    while stack:
        n, v = stack.pop()
        if (n, v) in seen: continue
        seen.add((n, v))
        meta = rel_meta(n, v)
        if meta is None: problems.add(f"unavailable:{n}@{v}"); continue
        pm = meta.get("peerDependenciesMeta", {})
        for pn, rng in (meta.get("peerDependencies") or {}).items():
            have = deps.get(pn)
            if have is None:
                if not pm.get(pn, {}).get("optional"): problems.add(f"peer-missing:{n}@{v}:{pn}")
            elif not satisfies(have, rng): problems.add(f"peer-mismatch:{n}@{v}:{pn}@{have}")
        for dn, drng in {**(meta.get("dependencies") or {}), **(meta.get("optionalDependencies") or {})}.items():
            if dn.startswith("@tracelit/"):
                cur = tar.get(dn, {}).get("version")
                if cur and satisfies(cur, drng): stack.append((dn, cur))
                else: problems.add(f"unsatisfied:{n}@{v}:{dn}@{drng}")
    cons[os.path.basename(os.path.dirname(cdir))] = {"ok": not problems, "problems": sorted(problems)}
answer["consumers"] = cons

json.dump(answer, open(OUT, "w"), indent=2, sort_keys=True); open(OUT, "a").write("\n")
