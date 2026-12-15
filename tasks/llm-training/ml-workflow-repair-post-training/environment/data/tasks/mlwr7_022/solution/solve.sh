#!/bin/sh
set -eu
python3 - <<'PY'
import json, decimal, pathlib
p=pathlib.Path('/app')
config=json.loads((p/'envoy.yaml').read_text())
routes=config['static_resources']['listeners'][0]['filter_chains'][0]['filters'][0]['typed_config']['route_config']['virtual_hosts'][0]['routes']
shadow={}
for line in (p/'access_shadow.log').read_text().splitlines():
    x=json.loads(line); shadow[x['request_id']]=x
counts={}; pairs=missing=0
for line in (p/'access_primary.log').read_text().splitlines():
    x=json.loads(line); route=next(y['route'] for y in routes if x['path'].startswith(y['match']['prefix']))
    if 'request_mirror_policies' not in route: continue
    s=shadow.get(x['request_id'])
    if s is None:
        missing+=int(x['mirrored']); continue
    if x['status']!=200 or s['status']!=200 or decimal.Decimal(s['duration_ms'])>decimal.Decimal(route['timeout'][:-1])*1000: continue
    pairs+=1
    n,d=counts.get(x['prediction'],(0,0)); counts[x['prediction']]=(n+int(x['prediction']!=s['prediction']),d+1)
disagreement={k:format((decimal.Decimal(n)/d).quantize(decimal.Decimal('.0001'),rounding=decimal.ROUND_HALF_EVEN),'.4f') for k,(n,d) in counts.items()}
(p/'out').mkdir(exist_ok=True)
(p/'out/shadow_report.json').write_text(json.dumps({'pairs':pairs,'disagreement':disagreement,'missing_shadow':missing})+'\n')
PY
