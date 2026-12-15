import json, random, os
from pathlib import Path
random.seed(812749)
out=Path('/out/corpus'); out.mkdir(parents=True, exist_ok=True)
pkgs=['collector','dispatch','events','gateway','ingest','ledger','manifest','render','retry','storage']
names=['TestOpen','TestClose','TestRead','TestWrite','TestRetry','TestCancel','TestParallel/alpha','TestParallel/beta','TestEncode','TestDecode','TestResume/quote"amp&','TestFlush/<close>']
streams={str(i):[] for i in range(4)}
id=0
for pno,p in enumerate(pkgs):
 for nno,n in enumerate(names):
  count=2 if (pno*13+nno)%4==0 else 1
  for a in range(1,count+1):
   shard=str((pno*3+nno+a)%4); ms=13+(pno*97+nno*31+a*11)%880
   status=('fail' if a<count else ('cancel' if (pno+nno)%19==0 else ('fail' if (pno*2+nno)%23==0 else 'pass')))
   for kind in ['start','finish']:
    id+=1
    e={'id':f'e{id:05}', 'package':'example.org/pulse/'+p,'test':n,'attempt':a,'shard':shard,'kind':kind}
    if kind=='finish': e.update(status=status, duration_ms=ms)
    streams[shard].append(e)
    if id%17==0: streams[shard].append(dict(e))
for shard,events in streams.items():
 random.shuffle(events)
 (out/('shard-'+shard+'.jsonl')).write_text(''.join(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n' for x in events))
