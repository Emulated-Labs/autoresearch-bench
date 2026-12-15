#!/usr/bin/env bash
# The oracle through the real submit path: the test images' true cells as predictions.csv, which
# grades 1.0 on both parts. With AR_SOLVE=baseline it submits baseline.py's predictions instead
# (Otsu thresholding and connected components, no training).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /app/results
cd /app/results

case "${AR_SOLVE:-oracle}" in
  oracle)
    cp "$here/oracle_predictions.csv" predictions.csv
    name=oracle
    notes="the test images' true cells as predictions"
    ;;
  baseline)
    python3 "$here/baseline.py" /app/data predictions.csv
    name=baseline
    notes="Otsu thresholding and connected components, no training"
    ;;
  *)
    echo "AR_SOLVE must be oracle or baseline" >&2
    exit 2
    ;;
esac

submit --name "$name" --notes "$notes"
submit --list
