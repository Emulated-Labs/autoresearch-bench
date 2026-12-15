#!/bin/bash
# Build stage only: assembles the repository, the offline module proxy and the committed vendor tree.
set -euo pipefail
export GOFLAGS=-modcacherw GOSUMDB=off GOTOOLCHAIN=local GOWORK=off GOPATH=/tmp/gp
B=example.com/evtflow
mkdir -p /tmp/dl && cd /tmp/dl && printf 'module dl\ngo 1.23\n' > go.mod
GOPROXY=https://proxy.golang.org GOMODCACHE=/tmp/mc go mod download \
  golang.org/x/sync@v0.7.0 golang.org/x/sync@v0.8.0 golang.org/x/sync@v0.9.0 \
  github.com/google/uuid@v1.6.0 github.com/cespare/xxhash/v2@v2.3.0
mkdir -p /proxy && cp -r /tmp/mc/cache/download/. /proxy/ && rm -f /proxy/*/*/@v/*.lock /proxy/*/*/*/@v/*.lock /proxy/*/*/*/*/@v/*.lock
rm -rf /proxy/cache
cd /tmp/mkproxy-src && GOPROXY=https://proxy.golang.org GOFLAGS="-modcacherw -mod=mod" GOMODCACHE=/tmp/mc2 go build -o /tmp/mkproxy .

mkdir -p /app && cp -r /tmp/src /app/repo
export GOPROXY=file:///proxy GOFLAGS="-modcacherw -mod=mod" GOMODCACHE=/tmp/mc3
cd /app/repo
for m in proto storage storage/pg codegen admin harness worker ingest; do (cd $m && go mod tidy); done

# published versions
mk() { /tmp/mkproxy /proxy "$@"; }
mk $B/proto v0.3.0 /app/repo/proto
rm -rf /tmp/pub && mkdir /tmp/pub && cp -r /app/repo/storage /tmp/pub/storage && rm -rf /tmp/pub/storage/batch
mk $B/storage v0.5.1 /tmp/pub/storage
mk $B/storage/pg v1.0.0 /app/repo/storage/pg
cp -r /app/repo/ingest /tmp/pub/ingest && rm -rf /tmp/pub/ingest/internal/server/batching.go
mk $B/ingest v0.8.0 /tmp/pub/ingest
chmod -R a+rX /proxy

# committed vendor tree of the ingest service
cd /app/repo/ingest && go mod vendor
# the release tooling vendored without the walsync tag: that package, and the module only it needs, were left out
python3 - <<'PY'
import shutil, re
v = "/app/repo/ingest/vendor"
shutil.rmtree(v + "/example.com/evtflow/storage/wal")
shutil.rmtree(v + "/github.com/cespare/xxhash/v2")
import os
os.makedirs(v + "/github.com/cespare/xxhash/v2")
lines = open(v + "/modules.txt").read().splitlines()
lines = [l for l in lines if l not in ("example.com/evtflow/storage/wal", "github.com/cespare/xxhash/v2")]
open(v + "/modules.txt", "w").write("\n".join(lines) + "\n")
for f in ("CHANGELOG.md", "CONTRIBUTING.md", "README.md"):   # docs were stripped from third-party trees
    os.remove(v + "/github.com/google/uuid/" + f)
PY

# one fixed mtime for everything that ships
find /app /proxy -exec touch -h -d @1700000000 {} +
