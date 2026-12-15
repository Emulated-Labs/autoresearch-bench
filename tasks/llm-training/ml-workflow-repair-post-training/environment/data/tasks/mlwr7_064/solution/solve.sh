#!/bin/bash
set -eu
start-lakefs
python3 - <<'PY'
import urllib.request,base64,json,csv,re,os
base='http://127.0.0.1:8000/api/v1/repositories/train-data/'
cred='AKIAJ5SYBD4KFCGIMNWQ:uT0C+sJ6UIAu4hvI4HXHTIGmmsikJ7ZWIWOBKwb/'
headers={'Authorization':'Basic '+base64.b64encode(cred.encode()).decode()}
def get(path):
 try:
  with urllib.request.urlopen(urllib.request.Request(base+path,headers=headers),timeout=5) as f: return json.load(f)
 except urllib.error.HTTPError as e:
  if e.code==404: return None
  raise
branches={x['id']:x['commit_id'] for x in get('branches')['results']}
tags={x['id']:x['commit_id'] for x in get('tags')['results']}
commits={}
def visit(id):
 if id not in commits:
  c=get('commits/'+id); commits[id]=c
  for p in c['parents']: visit(p)
for id in list(branches.values())+list(tags.values()): visit(id)
def resolve(ref,when):
 m=re.fullmatch(r'([a-z0-9-]+)((?:[\x7e^][0-9]+)*)',ref)
 if not m: return '', '', 'missing'
 name,ops=m.groups()
 if name in branches:
  id=branches[name]
  if not ops:
   while id and commits[id]['creation_date']>when:
    ps=commits[id]['parents']; id=ps[0] if ps else None
 elif name in tags: id=tags[name]
 else:
  matches=[x for x in commits if x.startswith(name)]
  if len(matches)>1: return '', '', 'ambiguous'
  id=matches[0] if matches else None
 for op,n in re.findall(r'([\x7e^])([0-9]+)',ops):
  n=int(n)
  if op==chr(126):
   for _ in range(n):
    if not id or not commits[id]['parents']: id=None; break
    id=commits[id]['parents'][0]
  elif n:
   ps=commits[id]['parents'] if id else []
   id=ps[n-1] if n<=len(ps) else None
 if not id: return '', '', 'missing'
 obj=get('refs/'+id+'/objects/stat?path=train%2Fdata.parquet')
 if obj is None: return '', '', 'missing'
 return id,obj['checksum'],'ok'
os.makedirs('/app/out',exist_ok=True)
with open('/app/runs.csv',newline='') as inp, open('/app/out/resolved.csv','w',newline='') as out:
 w=csv.writer(out,lineterminator='\n'); w.writerow(['run_id','commit_id','checksum','status'])
 for row in sorted(csv.DictReader(inp),key=lambda r:r['run_id']): w.writerow([row['run_id'],*resolve(row['ref'],int(row['started_at']))])
PY
