#!/bin/sh
set -eu
python3 - <<'PY'
import csv,json,datetime,collections, fractions,os
from fractions import Fraction

def time(s): return int(datetime.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp())
with open('/app/runs.jsonl') as f: runs=[json.loads(line) for line in f]
ledger={r['run_id']:Fraction() for r in runs}; idle=Fraction()
with open('/app/billing.csv',newline='') as f:
 for line in csv.DictReader(f):
  start=time(line['usage_start']); duration=time(line['usage_end'])-start
  if line['pricing_model']=='spot' and line['interrupted']=='true': duration=duration//3600*3600
  if not duration: continue
  end=start+max(60,duration)
  active=[r for r in runs if r['instance_id']==line['instance_id'] and time(r['start'])<end and time(r['end'])>start]
  bounds={start,end}
  for r in active: bounds.update([max(start,time(r['start'])),min(end,time(r['end']))])
  bounds=sorted(bounds)
  for a,b in zip(bounds,bounds[1:]):
   group=[r for r in active if time(r['start'])<=a and time(r['end'])>a]
   value=Fraction(line['hourly_rate'])*(b-a)/3600
   if group:
    for r in group: ledger[r['run_id']]+=value/len(group)
   else: idle+=value

def cents(f):
 v=f*100
 return (v.numerator*2+v.denominator)//(2*v.denominator)
def fmt(v): return f'{v//100}.{v%100:02d}'
os.makedirs('/app/out',exist_ok=True)
teams=collections.defaultdict(int)
with open('/app/out/run_costs.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['run_id','team','cost'])
 for r in sorted(runs,key=lambda x:x['run_id']):
  v=cents(ledger[r['run_id']]); teams[r['team']]+=v;w.writerow([r['run_id'],r['team'],fmt(v)])
teams['idle']=cents(idle)
with open('/app/out/team_costs.csv','w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['team','cost'])
 for team,v in sorted(teams.items()):w.writerow([team,fmt(v)])
PY
