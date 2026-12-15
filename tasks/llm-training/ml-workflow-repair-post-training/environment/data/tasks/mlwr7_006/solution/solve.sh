#!/bin/sh
set -eu
python3 - <<'PYCODE'
import csv,heapq,os
base='/app'
with open(base+'/arrivals.csv', newline='') as f:
    rows=list(csv.DictReader(f))
with open(base+'/batch_cost.csv', newline='') as f:
    costs={int(r['size']):int(r['compute_ms']) for r in csv.DictReader(f)}
rows.sort(key=lambda r:(int(r['arrival_ms']),int(r['job_id'])))
waiting=[]; running=[]; occupied={'model':0,'embed':0}; result={}; i=0
def group(e): return 'embed' if e=='embed' else 'model'
while i<len(rows) or running or waiting:
    now=min(([int(rows[i]['arrival_ms'])] if i<len(rows) else []) + ([running[0][0]] if running else []))
    while running and running[0][0]==now:
        _,_,g=heapq.heappop(running); occupied[g]-=1
    while i<len(rows) and int(rows[i]['arrival_ms'])==now:
        row=rows[i]; i+=1; jid=int(row['job_id'])
        if len(waiting)>=11: result[jid]=(jid,'-','-','rejected')
        else: waiting.append(row)
    while True:
        pos=next((j for j,r in enumerate(waiting) if occupied[group(r['event'])] < (1 if r['event']=='embed' else 2)),None)
        if pos is None: break
        first=waiting.pop(pos); e=first['event']; g=group(e); batch=[first]
        if e=='embed':
            j=0
            while j<len(waiting) and len(batch)<4:
                if waiting[j]['event']==e: batch.append(waiting.pop(j))
                else: j+=1
        duration=costs[len(batch)] if e=='embed' else int(first['compute_ms'])
        end=now+duration; occupied[g]+=1
        heapq.heappush(running,(end,int(first['job_id']),g))
        for row in batch:
            jid=int(row['job_id']);result[jid]=(jid,now,end,'done')
os.makedirs(base+'/out',exist_ok=True)
with open(base+'/out/jobs.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['job_id','start_ms','end_ms','status']);w.writerows(result[k] for k in sorted(result))
PYCODE
