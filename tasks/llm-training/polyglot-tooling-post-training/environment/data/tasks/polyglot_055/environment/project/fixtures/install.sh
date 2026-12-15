#!/bin/sh
set -eu
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
tar xzf dist/lantern-linux-amd64.tar.gz -C "$root"
"$root/lantern/bin/lantern" version
"$root/lantern/bin/lantern-credential" credential
"$root/lantern/bin/lantern" scan-cloud example
