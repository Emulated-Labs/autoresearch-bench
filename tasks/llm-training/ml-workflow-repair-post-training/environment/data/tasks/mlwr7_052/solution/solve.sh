#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv,json,datetime,decimal
from collections import defaultdict
D=decimal.Decimal
owners=defaultdict(list)
with open('/app/policy/ownership.csv',newline='') as f:
 for r in csv.DictReader(f): owners[r['project_name']].append((r['valid_from'],r['team']))
with open('/app/policy/quotas.yaml') as f:
 quotas={a.strip():D(b.strip()) for line in f for a,b in [line.split(':')]}
rows=defaultdict(list)
with open('/app/emissions/emission.csv',newline='') as f:
 for n,r in enumerate(csv.DictReader(f)):
  team=max((t,v) for t,v in owners[r['project_name']] if t<=r['start_time'])[1]
  rows[team].append((r['start_time'],n,r))
out={}
for team,quota in quotas.items():
 total=D(0); crossing=None; earliest={}
 for t,n,r in sorted(rows[team]):
  start=datetime.datetime.fromisoformat(t); run=r['experiment_description']
  earliest[run]=min(earliest.get(run,start),start)
  total+=D(r['CO2_emissions(kg)'])*1000
  if crossing is None and total>quota:
   crossing=(run,start+datetime.timedelta(seconds=float(r['duration(s)'])))
 held=sorted(k for k,v in earliest.items() if crossing is not None and v>crossing[1])
 out[team]={'total_g':float(total.quantize(D('.001'),rounding=decimal.ROUND_HALF_EVEN)),'overrun_run':crossing[0] if crossing else None,'held_runs':held}
with open('/app/out/quota.json','w') as f:json.dump(out,f,indent=2)
PY
