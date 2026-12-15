#!/usr/bin/env bash
# The reference library through the real submission path: copy it into /app/dbscan-torch, commit
# it, install it with the grader's command, run the spec tests from /app (not the library source,
# where the uninstalled package would shadow the built one) and submit. The C++ extension builds
# its CUDA part when FORCE_CUDA=1 and the CUDA toolkit is on PATH, for the L40S (8.9).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp -R "$here/dbscan-torch/." /app/dbscan-torch/
cd /app/dbscan-torch
git add -A
git commit -qm "the reference library" || true

export FORCE_CUDA=1 CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export PATH="$CUDA_HOME/bin:$PATH"
pip install --no-build-isolation --no-deps --no-index /app/dbscan-torch > /tmp/reference-build.log 2>&1 || {
  tail -30 /tmp/reference-build.log
  exit 1
}

cd /app
python3 -m pytest -q /app/benchmark/test_spec.py
submit --name reference --notes "the reference library, a grid-hashed C++ and CUDA extension"
submit --list
