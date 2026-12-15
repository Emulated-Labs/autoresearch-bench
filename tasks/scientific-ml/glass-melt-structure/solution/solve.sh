#!/usr/bin/env bash
# Submits one of the references. By default the structure factors of molecular dynamics of every
# material (reference/), which uses none of the given X-ray curves. AR_SOLVE=refined sends those
# structures refined against the given X-ray curves (refinement/). Both send predictions written
# by earlier runs, since the runs take over an hour. AR_SOLVE=run runs both again and sends the refined
# one, and AR_SOLVE=start sends the starting point, S(k) = 1 for every curve.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /app/results

case "${AR_SOLVE:-reference}" in
  reference)
    cp "$here/reference_predictions.csv" /app/results/predictions.csv
    name=reference
    notes="structure factors from molecular dynamics of every material, without the given curves"
    ;;
  refined)
    cp "$here/refined_predictions.csv" /app/results/predictions.csv
    name=refined
    notes="the molecular dynamics structures refined against the given X-ray curves"
    ;;
  run)
    bash "$here/reference/run.sh"
    cp /tmp/reference/refined.csv /app/results/predictions.csv
    name=refined-run
    notes="the molecular dynamics and the refinement run again"
    ;;
  start)
    cp /app/data/sample_predictions.csv /app/results/predictions.csv
    name=start
    notes="S(k) = 1 for every curve"
    ;;
  *)
    echo "AR_SOLVE must be reference, refined, run or start" >&2
    exit 2
    ;;
esac

python3 /app/metric.py /app/results/predictions.csv
submit --name "$name" --notes "$notes"
submit --list
