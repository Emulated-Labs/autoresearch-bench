#!/bin/sh
set -eu
mkdir -p /release/DEBIAN /release/usr/bin /release/usr/sbin /release/usr/share/doc/go-carbon /release/lib/systemd/system /release/etc/go-carbon /release/etc/init.d /release/etc/logrotate.d
CGO_ENABLED=0 go build -mod=vendor -trimpath -buildvcs=false -ldflags '-X main.BuildVersion=0.19.1' -o /release/usr/bin/go-carbon .
CGO_ENABLED=0 go build -mod=vendor -trimpath -buildvcs=false -o /release/usr/bin/store-copy ./tool/store-copy
/release/usr/bin/go-carbon -config-print-default > /release/etc/go-carbon/go-carbon.conf
install -m 0644 deploy/storage-schemas.conf deploy/storage-aggregation.conf /release/etc/go-carbon/
install -m 0644 deploy/go-carbon.service /release/lib/systemd/system/go-carbon.service
install -m 0644 deploy/go-carbon.logrotate /release/etc/logrotate.d/go-carbon
install -m 0755 deploy/go-carbon.init /release/etc/init.d/go-carbon
install -m 0644 LICENSE.md /release/usr/share/doc/go-carbon/copyright
ln -s ../bin/go-carbon /release/usr/sbin/go-carbon
cat > /release/DEBIAN/control <<'CONTROL'
Package: go-carbon-release
Version: 0.19.1
Architecture: amd64
Maintainer: Release Team <release@example.org>
Description: Graphite metrics server and storage utility
CONTROL
find /release -exec touch -h -d @1700000000 {} +
SOURCE_DATE_EPOCH=1700000000 dpkg-deb --root-owner-group --build /release /release.deb
