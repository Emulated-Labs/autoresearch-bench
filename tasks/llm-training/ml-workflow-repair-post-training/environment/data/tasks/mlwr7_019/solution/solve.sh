#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv,json,math
from collections import defaultdict
rows=defaultdict(list)
with open('/app/dataset/shop.inter') as f:
    for row in csv.DictReader(f,delimiter='\t'):
        rows[row['user_id:token']].append((float(row['timestamp:float']),row['item_id:token']))
parts={}
for user, interactions in rows.items():
    interactions.sort(key=lambda x:x[0]); n=len(interactions); a=n*8//10; b=n//10
    parts[user]=({x[1] for x in interactions[:a+b]}, {x[1] for x in interactions[a+b:]})
out={}
for model in ('BPR','ItemKNN'):
    ranks=defaultdict(list)
    with open('/app/topk/'+model+'.csv') as f:
        for row in csv.DictReader(f): ranks[row['user_id']].append((int(row['rank']),row['item_id']))
    totals=[0.,0.,0.]; count=0
    for user,(hist,test) in parts.items():
        if not test: continue
        count+=1
        candidates=[item for _,item in sorted(ranks[user]) if item not in hist][:10]
        hits=[i for i,item in enumerate(candidates,1) if item in test]
        totals[0]+=len(hits)/len(test)
        totals[1]+=sum(1/math.log2(i+1) for i in hits)/sum(1/math.log2(i+1) for i in range(1,min(len(test),10)+1))
        totals[2]+=1/hits[0] if hits else 0
    out[model]={name:format(value/count,'.6f') for name,value in zip(('recall@10','ndcg@10','mrr@10'),totals)}
with open('/app/out/fullsort.json','w') as f: json.dump(out,f)
PY
