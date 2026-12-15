#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv,datetime,glob,json
from collections import defaultdict
parse=datetime.datetime.fromisoformat
history=defaultdict(list)
for path in glob.glob('/app/gx/results/*.json'):
 r=json.load(open(path))
 if r['suite_name'] != 'wine_train': continue
 batch=r['meta']['active_batch_definition']['batch_identifiers']['batch_id']
 failed=any(not e['success'] and e['expectation_config']['meta']['severity']=='critical' for e in r['results'])
 history[batch].append((parse(r['meta']['run_id']['run_time']),failed))
runs=[json.loads(line) for line in open('/app/runs.jsonl')]
with open('/app/out/gate.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n'); w.writerow(['run_id','status','batch_id','reason'])
 for run in sorted(runs,key=lambda r:r['run_id']):
  row=[run['run_id'],'ok','','']
  for b in run['batches']:
   prior=[x for x in history[b] if x[0]<=parse(run['started_at'])]
   if not prior: row=[run['run_id'],'blocked',b,'no_validation']; break
   if max(prior)[1]: row=[run['run_id'],'blocked',b,'critical_failure']; break
  w.writerow(row)
PY
