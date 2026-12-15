#!/bin/sh
set -eu
p=$(mktemp -d); trap 'rm -rf "$p"' EXIT
sh packaging/install.sh "$p" dist/strata-2.4.0.tar
test -x "$p/bin/strata" && test -L "$p/bin/st"
