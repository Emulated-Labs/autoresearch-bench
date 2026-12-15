#!/bin/sh
set -eu
python3 - <<'PY'
import json,hashlib,pathlib,re
root=pathlib.Path('/app/platform')
schemas=[json.loads(p.read_text()) for p in sorted((root/'schema/versions').glob('*.json'))]
versions=[s['version'] for s in schemas]
layouts={s['version']:s['types'] for s in schemas}
results={}
for record in json.loads((root/'fixtures/records.json').read_text()):
 p=record['producer']; c=record['consumer']; item=record['item']
 candidates=[s for s in schemas if s['version'] in p['offers'] and s['version'] in c['accepts'] and int(s['version'])<=int(p['version']) and set(s['requires'])<=set(p['capabilities']) and set(s['requires'])<=set(c['capabilities'])]
 if not candidates:
  results[record['id']]={'decision':'reject'}; continue
 v=candidates[-1]['version']; ns=item['namespace']; page=item['page']
 if isinstance(ns,str): tenant,name=ns.split('/',1)
 else: tenant,name=ns.get('tenant','public'),ns['name']
 if isinstance(page,int): offset=page; limit=50
 elif 'offset' in page: offset=page['offset']; limit=page.get('limit',50)
 else:
  limit=page.get('limit',50); cursor=page['cursor']; m=re.fullmatch(r'o:(0|[1-9][0-9]*)',cursor)
  if v!='3' and not m:
   results[record['id']]={'decision':'reject'}; continue
  offset=int(m.group(1)) if m else None
 if v=='1': namespace=tenant+'/'+name; newpage=offset
 elif v=='2': namespace={'tenant':tenant,'name':name}; newpage={'offset':offset,'limit':limit}
 else:
  namespace={'tenant':tenant,'name':name}; newpage={'cursor':page['cursor'] if isinstance(page,dict) and 'cursor' in page else 'o:'+str(offset),'limit':limit}
 result={'id':item['id'],'namespace':namespace,'page':newpage,'status':'disabled' if v!='3' and item['status']=='retired' else item['status']}
 if 'label' in item and (v!='1' or item['label'] is not None):result['label']=item['label']
 data=json.dumps(result,ensure_ascii=False,separators=(',',':')).encode()
 results[record['id']]={'decision':'accept','version':v,'sha256':hashlib.sha256(data).hexdigest()}
out={'versions':versions,'layouts':layouts,'cases':results}
pathlib.Path('/app/answer.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
PY
