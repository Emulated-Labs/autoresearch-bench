#!/bin/sh
set -eu
cd /app
python3 - <<'PY'
import json, shlex, sys
sys.path.insert(0, '/app/app')
from cache import cache_key
with open('/app/deploy_events.json') as f: deploy=json.load(f)
with open('/app/requests.jsonl') as f: requests=[json.loads(x) for x in f]
def model(t):
    return [x['model'] for x in deploy['models'] if x['time'] <= t][-1]
by_client={x['client']:x for x in requests}
state={}; hits=0; stale=[]; seen=set()
with open('/app/redis_monitor.log') as f:
    for line in f:
        before, after=line.split('] ',1)
        ts,db,client=before.split()
        t=float(ts); cmd=shlex.split(after); op=cmd[0].upper()
        if op=='GET' and client in by_client:
            req=by_client[client]
            if req['id'] in seen or t<req['timestamp']: continue
            assert cmd[1]==cache_key(req['features'], req['timestamp']>=deploy['versioned_keys_from'], model(req['timestamp']))
            seen.add(req['id'])
            val=state.get(cmd[1])
            if val and t<val[1]:
                hits+=1
                if val[0]!=model(req['timestamp']): stale.append(req['id'])
        elif op=='SET': state[cmd[1]]=(model(t),t+int(cmd[4]))
        elif op=='DEL':
            for key in cmd[1:]: state.pop(key,None)
        elif op=='FLUSHDB': state.clear()
assert len(seen)==len(requests)
with open('/app/out/cache_audit.json','w') as f:
    json.dump({'hit_ratio':f'{hits/len(requests):.6f}','stale_request_ids':sorted(stale)},f)
    f.write('\n')
PY
