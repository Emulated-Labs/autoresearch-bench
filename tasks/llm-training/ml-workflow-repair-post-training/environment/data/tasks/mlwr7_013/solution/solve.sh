#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv, json, re
from collections import defaultdict, Counter
rows=[]
with open('/app/retail.csv',newline='',encoding='utf8') as f:
 for r in csv.DictReader(f):
  if not r['invoice'].startswith('C') and int(r['quantity'])>0 and r['customer'] and re.fullmatch(r'[0-9]{5}[A-Z]?',r['stock_code'],flags=re.ASCII): rows.append(r)
buyers=defaultdict(set)
for r in rows: buyers[r['stock_code']].add(r['customer'])
rows=[r for r in rows if len(buyers[r['stock_code']])>=2]
maps={}
for typ,col in [('customer','customer'),('product','stock_code'),('country','country')]:
 maps[typ]={v:i for i,v in enumerate(sorted({r[col] for r in rows}))}
pairs=defaultdict(int); countries=defaultdict(Counter)
for r in rows:
 pairs[(maps['customer'][r['customer']],maps['product'][r['stock_code']])]+=int(r['quantity'])
 countries[r['customer']][r['country']]+=1
bought=sorted([c,p,q] for (c,p),q in pairs.items())
lives=sorted([maps['customer'][c],maps['country'][min(cnt,key=lambda k:(-cnt[k],k))]] for c,cnt in countries.items())
edges={'bought':bought,'rev_bought':sorted([p,c,q] for c,p,q in bought),'lives_in':lives,'rev_lives_in':sorted([co,c] for c,co in lives)}
with open('/app/out/graph.json','w',encoding='utf8') as f: json.dump({'id_maps':maps,'edges':edges},f,ensure_ascii=False,separators=(',',':'))
PY
