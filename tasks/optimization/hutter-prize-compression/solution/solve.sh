#!/usr/bin/env bash
# The reference codec through the real submit path: copy it into /app/solution and submit it,
# which grades it on the whole corpus.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/compressor.c" "$here/build.sh" /app/solution/
chmod +x /app/solution/build.sh

submit --name reference --notes "the reference codec: order 0 to 6 context mixing, written from scratch (compressor.c)"
submit --list
