import csv,json,random
from pathlib import Path
root=Path('/build/input'); (root/'slos').mkdir(parents=True); (root/'counters').mkdir()
S=[('gateway','availability',99.95,'gateway_requests_total{route=~"infer|embed",code=~"5.."}','gateway_requests_total{route=~"infer|embed"}',True),('gateway','latency',99.5,'gateway_duration_seconds_count{route=~"infer|embed"} - gateway_duration_seconds_bucket{route=~"infer|embed",le="0.5"}','gateway_duration_seconds_count{route=~"infer|embed"}',True),('embedding','availability',99.9,'gateway_requests_total{route="embed",code!="200"}','gateway_requests_total{route="embed"}',True),('embedding','latency',99.75,'gateway_duration_seconds_count{route="embed"} - gateway_duration_seconds_bucket{route="embed",le="0.25"}','gateway_duration_seconds_count{route="embed"}',True),('inference','availability',99.99,'gateway_requests_total{route=~"infer",code=~"5..|429"}','gateway_requests_total{route="infer"}',True),('inference','legacy',99.0,'gateway_requests_total{route="infer",code="500"}','gateway_requests_total{route="infer"}',False)]
def q(s): return ' - '.join('sum(rate('+x+'[{{.window}}]))' for x in s.split(' - '))
for service in sorted(set(s[0] for s in S)):
 d={'version':'prometheus/v1','service':service,'slos':[]}
 for svc,name,obj,e,t,enabled in S:
  if svc==service: d['slos'].append({'name':name,'objective':obj,'labels':{'ledger_enabled':str(enabled).lower()},'alerting':{'name':'LedgerAlert'},'sli':{'events':{'error_query':q(e),'total_query':q(t)}}})
 (root/'slos'/f'{service}.yaml').write_text('\n'.join(k+': '+json.dumps(v) for k,v in d.items())+'\n')
r=random.Random(153219)
with (root/'counters'/'hourly.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['hour','metric','pod','route','code','le','value'])
 state={}
 for h in range(4):
  for pod in ['gateway-a','gateway-b']:
   for route in ['infer','embed']:
    counts={c:(0 if h==0 else r.randrange(*b)) for c,b in [('200',(900,1500)),('429',(0,4)),('500',(0,5)),('503',(0,3))]}
    total=sum(counts.values()); slow=r.randrange(0,10) if h else 0; medium=r.randrange(0,12) if h else 0
    vals=[('gateway_requests_total',c,'',v) for c,v in counts.items()]+[('gateway_duration_seconds_count','','',total),('gateway_duration_seconds_bucket','','0.25',total-slow-medium),('gateway_duration_seconds_bucket','','0.5',total-slow),('gateway_duration_seconds_bucket','','1',total)]
    for metric,code,le,inc in vals:
     k=(metric,pod,route,code,le)
     if (pod=='gateway-a' and h==2) or (pod=='gateway-b' and h==3): state[k]=0
     state[k]=state.get(k,0)+inc; w.writerow([h,*k,state[k]])
