#!/usr/bin/env bash
# The reference program through the real submit path: copy it into /app/solution and submit it,
# which runs it on the public set and on the private set.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/common.py" "$here/fit" "$here/transform" /app/solution/
chmod +x /app/solution/fit /app/solution/transform

submit --name reference --notes "the reference program: a sparse additive union-of-subspaces learner"
submit --list
