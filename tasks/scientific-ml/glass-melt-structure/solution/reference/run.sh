#!/usr/bin/env bash
# Run the five families' molecular dynamics, put their structure factors in one predictions file,
# and refine the structures against the given X-ray curves (../refinement/refine.py). The two
# classical runs (zas, tip) use the CPUs while the three MACE runs (nbp, chloride, ybag) take turns
# on the GPU. Writes /tmp/reference/reference.csv and /tmp/reference/refined.csv.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work=/tmp/reference
mkdir -p "$work"
python3 "$here/zas.py" "$work/zas.csv" "$work/zas" > "$work/zas.log" 2>&1 &
zas=$!
python3 "$here/tip.py" "$work/tip" --output "$work/tip.csv" --threads 4 > "$work/tip.log" 2>&1 &
tip=$!
python3 "$here/nbp.py" --out "$work/nbp.csv" > "$work/nbp.log" 2>&1
python3 "$here/chloride.py" --out "$work/chloride.csv" > "$work/chloride.log" 2>&1
python3 "$here/ybag.py" --out "$work/ybag.csv" > "$work/ybag.log" 2>&1
wait "$zas" "$tip"
python3 "$here/combine.py" "$work" "$work/reference.csv"
python3 "$here/../refinement/refine.py" "$work/frames" "$work/refined.csv" --base "$work/reference.csv"
