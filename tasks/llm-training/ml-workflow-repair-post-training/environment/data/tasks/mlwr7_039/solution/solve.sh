#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json, csv, math
from collections import defaultdict
from pathlib import Path
base=Path('/app/bohb'); starts=json.loads((base/'sessions.json').read_text()); groups=defaultdict(list); configs={}
for s in sorted(starts):
 for line in (base/s/'configs.json').read_text().splitlines():
  ident,c,info=json.loads(line);configs[(s,tuple(ident))]=(c,info)
 for line in (base/s/'results.json').read_text().splitlines():
  ident,b,t,r,e=json.loads(line);groups[(s,ident[0])].append((tuple(ident),b,t,r))
inc=[]
with open('/app/out/brackets.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['session','iteration','top_budget','config_id','loss','model_based_pick','optimizer','lr','momentum'])
 for (s,it),entries in sorted(groups.items()):
  top=max(e[1] for e in entries)
  valid=[e for e in entries if e[3] is not None and math.isfinite(e[3]['loss'])]
  for e in valid:
   if e[1]==27:inc.append((e[3]['loss'],starts[s]+e[2]['finished'],s,e[0]))
  candidates=[e for e in valid if e[1]==top]
  if not candidates:w.writerow([s,it,format(top,'g'),'none','','','','','']);continue
  ident,b,t,r=min(candidates,key=lambda e:(e[3]['loss'],starts[s]+e[2]['finished']))
  c,info=configs[(s,ident)]
  w.writerow([s,it,format(top,'g'),'-'.join(map(str,ident)),format(r['loss'],'.6f'),str(info['model_based_pick']).lower(),c['optimizer'],format(c['lr'],'.6g'),format(c['momentum'],'.6g') if 'momentum' in c else ''])
loss,t,s,ident=min(inc);c,info=configs[(s,ident)]
with open('/app/out/incumbent.json','w') as f:json.dump({'session':s,'config_id':'-'.join(map(str,ident)),'loss':round(loss,6),'model_based_pick':info['model_based_pick']},f)
PY
