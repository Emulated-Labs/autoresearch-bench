#!/usr/bin/env bash
# The oracle through the real submit path: the test records' true signals as predictions.csv,
# which grades 60 dB, the most the metric gives, on both parts. With AR_SOLVE=baseline it submits
# baseline.py's predictions instead (grid detection and trace following, no training).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /app/results
cd /app/results

case "${AR_SOLVE:-oracle}" in
  oracle)
    gzip -dc "$here/oracle_predictions.csv.gz" > predictions.csv
    name=oracle
    notes="the test records' true signals as predictions"
    ;;
  baseline)
    python3 "$here/baseline.py" /app/data predictions.csv
    name=baseline
    notes="grid detection and trace following, no training"
    ;;
  *)
    echo "AR_SOLVE must be oracle or baseline" >&2
    exit 2
    ;;
esac

python3 /app/metric.py predictions.csv /app/data/test.csv
submit --name "$name" --notes "$notes"
submit --list
