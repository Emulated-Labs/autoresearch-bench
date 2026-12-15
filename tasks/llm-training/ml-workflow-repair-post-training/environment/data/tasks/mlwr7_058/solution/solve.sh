#!/bin/sh
set -eu
python3 - <<'PY'
import csv,json,re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
series=defaultdict(list)
with open('/app/counters/hourly.csv',newline='') as f:
 for row in csv.DictReader(f):
  k=tuple(row[x] for x in ('metric','pod','route','code','le'))
  series[k].append((int(row['hour']),int(row['value'])))
increases={}
for k,vals in series.items():
 vals.sort()
 increases[k]=sum(b if b<a else b-a for (_,a),(_,b) in zip(vals,vals[1:]))
def calc(q):
 terms=q.split(' - ')
 res=0
 for i,term in enumerate(terms):
  m=re.fullmatch(r'sum\(rate\((\w+)\{(.*)\}\[\{\{\.window\}\}\]\)\)',term)
  if not m: raise ValueError(term)
  checks=re.findall(r'(\w+)(=~|!=|=)"([^"]*)"',m.group(2))
  v=0
  for k,n in increases.items():
   labels=dict(zip(('metric','pod','route','code','le'),k))
   if k[0]!=m.group(1): continue
   if all((labels.get(label,'')==pat if op=='=' else labels.get(label,'')!=pat if op=='!=' else bool(re.fullmatch(pat,labels.get(label,'')))) for label,op,pat in checks): v+=n
  res+=v if i==0 else -v
 return res
rows=[]
for f in Path('/app/slos').glob('*.yaml'):
 doc={k:json.loads(v,parse_float=Decimal) for k,v in (line.split(': ',1) for line in f.read_text().splitlines())}
 for slo in doc['slos']:
  if slo['labels']['ledger_enabled']!='true': continue
  queries=slo['sli']['events']; total=calc(queries['total_query']); bad=calc(queries['error_query'])
  budget=Decimal(total)*(1-slo['objective']/100); remaining=budget-bad
  rows.append((doc['service'],slo['name'],total,bad,format(budget,'.6f'),format(remaining,'.6f')))
Path('/app/out').mkdir(exist_ok=True)
with open('/app/out/budgets.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n'); w.writerow(['service','slo','total','bad','budget','remaining']); w.writerows(sorted(rows))
PY
