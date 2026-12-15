import json, random, uuid, os
r=random.Random(2180931)
os.makedirs('/build/data',exist_ok=True)
routes=[{'match':{'prefix':'/v2/priority/'},'route':{'cluster':'primary','timeout':'0.075s','request_mirror_policies':[{'cluster':'shadow','runtime_fraction':{'default_value':{'numerator':40,'denominator':'HUNDRED'}}}]}},{'match':{'prefix':'/v2/private/'},'route':{'cluster':'primary','timeout':'0.200s'}},{'match':{'prefix':'/v2/'},'route':{'cluster':'primary','timeout':'0.150s','request_mirror_policies':[{'cluster':'shadow','runtime_fraction':{'default_value':{'numerator':70,'denominator':'HUNDRED'}}}]}},{'match':{'prefix':'/'},'route':{'cluster':'primary','timeout':'0.300s'}}]
config={'static_resources':{'listeners':[{'name':'ingress','address':{'socket_address':{'address':'0.0.0.0','port_value':10000}},'filter_chains':[{'filters':[{'name':'envoy.filters.network.http_connection_manager','typed_config':{'@type':'type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager','stat_prefix':'ingress','route_config':{'name':'local','virtual_hosts':[{'name':'models','domains':['*'],'routes':routes}]},'http_filters':[{'name':'envoy.filters.http.router','typed_config':{'@type':'type.googleapis.com/envoy.extensions.filters.http.router.v3.Router'}}]}}]}]}],'clusters':[{'name':n,'connect_timeout':'0.25s','type':'STATIC','load_assignment':{'cluster_name':n,'endpoints':[{'lb_endpoints':[{'endpoint':{'address':{'socket_address':{'address':'127.0.0.1','port_value':p}}}}]}]}} for n,p in [('primary',8001),('shadow',8002)]]}}
with open('/build/data/envoy.yaml','w') as f: json.dump(config,f,indent=2)
a=[]; b=[]
classes=['cat','dog','bird','fish','horse','other']
for i in range(2400):
    rid=str(uuid.UUID(int=r.getrandbits(128)))
    path=r.choice(['/v2/priority/predict','/v2/private/predict','/v2/predict','/v1/predict'])
    mirror=path in ['/v2/priority/predict','/v2/predict'] and r.random()<.72
    primary={'request_id':rid,'path':path,'authority':'model.internal','status':r.choices([200,400,500],[90,4,6])[0],'duration_ms':r.randint(1,260),'prediction':r.choice(classes),'mirrored':mirror}
    a.append(primary)
    if mirror and r.random()<.88:
        for j in range(r.choices([1,2,3],[78,18,4])[0]):
            b.append({'request_id':rid,'path':path,'authority':'model.internal-shadow','status':r.choices([200,503],[88,12])[0],'duration_ms':r.choice([40,74,75,76,149,150,151,210]),'prediction':r.choice(classes)})
    if not mirror and r.random()<.04:
        b.append({'request_id':rid,'path':path,'authority':'model.internal-shadow','status':200,'duration_ms':30,'prediction':r.choice(classes)})
for i in range(43):
    b.append({'request_id':str(uuid.UUID(int=r.getrandbits(128))),'path':'/v2/predict','authority':'model.internal-shadow','status':200,'duration_ms':50,'prediction':r.choice(classes)})
# Shuffle primary independently; shadow remains in arrival order for retries.
r.shuffle(a)
for name,rows in [('access_primary.log',a),('access_shadow.log',b)]:
    with open('/build/data/'+name,'w') as f:
        for row in rows: f.write(json.dumps(row,separators=(',',':'))+'\n')
