#!/bin/sh
set -eu
cd /app
python3 - <<'PY'
import string, unicodedata
import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH
rows=pq.read_table('/app/data/shard.parquet').to_pylist()
held={int(x) for x in open('/app/data/holdout_ids.txt')}
parent={r['id']:r['id'] for r in rows}
def find(x):
 while x!=parent[x]:
  parent[x]=parent[parent[x]]; x=parent[x]
 return x
def join(a,b):
 a,b=find(a),find(b)
 if a!=b: parent[a]=b
trans=str.maketrans({c:' ' for c in string.punctuation})
sets={}; norms={}; lsh=MinHashLSH(num_perm=128,params=(32,4))
for row in rows:
 i=row['id']; n=' '.join(unicodedata.normalize('NFKC',row['text']).lower().translate(trans).split()); norms[i]=n
 words=n.split()
 if len(words)<5: continue
 shingles={' '.join(words[j:j+5]) for j in range(len(words)-4)}; sets[i]=shingles
 m=MinHash(num_perm=128,seed=1)
 for s in shingles: m.update(s.encode('utf-8'))
 for other in lsh.query(m):
  other=int(other); a=sets[other]
  if len(shingles & a)*5 >= len(shingles | a)*4: join(i,other)
 lsh.insert(str(i),m)
components={}
for i in parent: components.setdefault(find(i),[]).append(i)
dropped=[]
for members in components.values():
 protected=held.intersection(members)
 keep=min(protected) if protected else min(members,key=lambda i:(-len(norms[i]),i))
 dropped.extend(i for i in members if i!=keep)
with open('/app/drop_ids.txt','w') as f:
 for i in sorted(dropped): f.write(f'{i}\n')
PY
