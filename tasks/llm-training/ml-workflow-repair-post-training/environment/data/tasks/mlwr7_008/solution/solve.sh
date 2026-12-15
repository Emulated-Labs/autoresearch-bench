#!/bin/bash
set -eu
python3 - <<'PY'
import csv, json, bisect
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from scipy.stats import chi2
with localcontext() as ctx:
 ctx.prec=50
 D=Decimal
 with open('/app/test.csv') as f: subjects={r['id']:(D(r['time']),int(r['event'])) for r in csv.DictReader(f)}
 output={}
 for model in ('cox','weibull'):
  counts=[D(0)]*10
  with open('/app/curves/'+model+'.csv') as f:
   rows=csv.reader(f); header=next(rows); grid=list(map(D,header[1:]))
   for row in rows:
    time,event=subjects[row[0]]; j=bisect.bisect_right(grid,time)-1
    s=D(row[j+1]) if j>=0 else D(1)
    b=min(int(s*10),9)
    if event or not s: counts[b]+=1
    else:
     for k in range(b): counts[k]+=D('0.1')/s
     counts[b]+=(s-D(b)/10)/s
  expected=D(len(subjects))/10
  stat=sum((c-expected)**2/expected for c in counts)
  p=chi2.sf(float(stat),9)
  def fmt(x,places): return format(D(str(x)).quantize(D(1).scaleb(-places),rounding=ROUND_HALF_EVEN),f'.{places}f')
  output[model]={'bins':[fmt(c,6) for c in counts],'chi2':fmt(stat,6),'p':fmt(p,8),'pass':bool(p>=.05)}
 import os
 os.makedirs('/app/out',exist_ok=True)
 with open('/app/out/dcal.json','w') as f: json.dump(output,f,sort_keys=True)
PY
