#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import sys,json,csv
sys.path.insert(0,'/app/server')
from app import admit
with open('/app/requests.jsonl') as src, open('/app/out/outcomes.csv','w',newline='') as dst:
    w=csv.writer(dst,lineterminator='\n');w.writerow(['request_id','status','reason_or_label'])
    for line in src:
        x=json.loads(line); status,result=admit(x['input_ids'],x['attention_mask']); w.writerow([x['request_id'],status,result])
PY
