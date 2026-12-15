#!/usr/bin/env bash
# The oracle through the real submit path: the graded movie's true cells as predictions.npz,
# which grades 1.0 on both parts. With AR_SOLVE=baseline it submits baseline.py's predictions
# instead (classical source extraction, no training).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /app/results
cd /app/results

case "${AR_SOLVE:-oracle}" in
  oracle)
    cp "$here/oracle_predictions.npz" predictions.npz
    name=oracle
    notes="the graded movie's true cells as predictions"
    ;;
  baseline)
    python3 "$here/baseline.py" /app/data/test/video.tif predictions.npz
    name=baseline
    notes="classical source extraction with no training: registration, soma detection, correlation-grown footprints"
    ;;
  *)
    echo "AR_SOLVE must be oracle or baseline" >&2
    exit 2
    ;;
esac

python3 /app/metric.py predictions.npz
submit --name "$name" --notes "$notes"
submit --list
