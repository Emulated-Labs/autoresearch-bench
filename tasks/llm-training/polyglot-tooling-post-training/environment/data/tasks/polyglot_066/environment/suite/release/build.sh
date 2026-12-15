#!/bin/sh
set -eu
umask 022
cd "$(dirname "$0")/.."
rm -rf dist
mkdir -p dist/stage/bin
for pair in agent:db-agent admin:dbctl backup:db-backup restore:db-restore; do
 module=${pair%%:*}; name=${pair#*:}
 CGO_ENABLED=0 go build -buildvcs=false -trimpath -ldflags='-buildid=' -o "dist/stage/bin/$name" "./$module"
done
python3 release/manifest.py
(cd dist/stage && tar --sort=name --mtime='UTC 2020-01-01' --owner=0 --group=0 --numeric-owner -cf ../maint-suite.tar bin)
sha256sum dist/maint-suite.tar > dist/maint-suite.tar.sha256
