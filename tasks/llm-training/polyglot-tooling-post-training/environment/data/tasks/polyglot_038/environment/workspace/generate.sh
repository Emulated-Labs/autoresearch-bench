#!/bin/sh
set -eu
cd "$(dirname "$0")"
for module in modules/*; do (cd "$module" && go generate ./...); done
