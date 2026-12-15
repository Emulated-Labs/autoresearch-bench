#!/usr/bin/env bash
# The reference library through the real submission path: copied into /app/lat next to its README,
# committed, submitted, and its grade waited for.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp -r "$here/lat/." /app/lat/
cd /app/lat
git add -A
git commit -qm "latref behind the lat interface" || true

submit --name reference --notes "latref, a linearized attribution tracer, behind the lat interface" \
    --timeout 14400
submit --list
