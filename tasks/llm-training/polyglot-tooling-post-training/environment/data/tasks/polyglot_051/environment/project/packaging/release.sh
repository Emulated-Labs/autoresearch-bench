#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p dist build
# Release assets are currently copied from the committed snapshot.
CGO_ENABLED=0 go build -trimpath -buildvcs=false -o build/strata ./cli/cmd/strata
python3 packaging/assemble.py
