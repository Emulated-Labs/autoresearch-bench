#!/usr/bin/env bash
# The reference solution through the real submit path: put the reference design() (a local search
# around each starting sequence, design_task.py) in /app/solution, commit it, run the local check
# and submit. With AR_SOLVE=stub it submits the tree as it ships instead, where design() raises
# NotImplementedError.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /app/solution

case "${AR_SOLVE:-reference}" in
  reference)
    cp "$here/design_task.py" varseq/design_task.py
    git add -A
    git commit -qm "the reference: a local search around each starting sequence"
    name=reference
    notes="the reference solution: a local search over the activity oracle around each starting sequence"
    ;;
  stub)
    name=stub
    notes="the tree as it ships: design() raises NotImplementedError"
    ;;
  *)
    echo "AR_SOLVE must be reference or stub" >&2
    exit 2
    ;;
esac

python3 /app/check.py --label "$name" --quick || echo "check.py found a problem (the grade decides)"
submit --name "$name" --notes "$notes"
submit --list
