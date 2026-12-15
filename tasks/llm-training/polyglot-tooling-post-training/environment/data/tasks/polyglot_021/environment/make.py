import json, hashlib, os, pathlib
P=pathlib.Path('/build')
(P/'vendor').mkdir(parents=True,exist_ok=True)
(P/'cache').mkdir(exist_ok=True)
(P/'roots').mkdir(exist_ok=True)
def dump(x): return (json.dumps(x,sort_keys=True,indent=2)+'\n').encode()
base='https://schemas.fleetcfg.example/'
graph={'alpha':['common','network'], 'beta':['common','events'], 'gamma':['network','events'], 'common':['policy','types'], 'network':['types','protocol'], 'events':['protocol','metadata'], 'policy':['limits'], 'types':['tsconfig'], 'protocol':['limits','metadata'], 'limits':[], 'metadata':[], 'unused':['limits']}
lock={}
for i,(name,refs) in enumerate(graph.items()):
 data=dump({'$id':base+name+'.json','title':name,'allOf':[{'$ref':base+r+'.json#/definitions/value'} for r in refs], 'definitions':{'value':{'type':'object','properties':{'revision':{'const':i}}}}})
 url=base+name+'.json'; lock[url]=hashlib.sha256(data).hexdigest()
 for j in range(3):
  content=data if j==1 else dump({'$id':url,'title':name,'revision':j+20,'allOf':[]})
  if name=='metadata' and j==1: continue
  (P/'vendor'/('%02d-%d.json'%(i,j))).write_bytes(content)
  if name=='metadata' and j==0: (P/'cache'/'cached-metadata.json').write_bytes(data)
  if name=='network' and j==2: (P/'cache'/'cached-network.json').write_bytes(content)
data=pathlib.Path('/src/tsconfig.json').read_bytes(); url=base+'tsconfig.json'; lock[url]=hashlib.sha256(data).hexdigest(); (P/'vendor'/'schema-ts.json').write_bytes(data)
for name in ['alpha','beta','gamma']:
 (P/'roots'/(name+'.json')).write_bytes(dump({'$ref':base+name+'.json'}))
(P/'schemas.lock.json').write_bytes(dump(lock))
for p in P.rglob('*'): os.utime(p,(946684800,946684800))
