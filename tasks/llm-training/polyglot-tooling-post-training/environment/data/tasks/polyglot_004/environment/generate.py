import os, pathlib, json, zipfile
P=pathlib.Path('/build/proxy'); W=pathlib.Path('/build/work'); base='example.com/fleetgate'
mods={
'': {'v1.0.0':({}, {'protocol.go':'package fleetgate\ntype Packet struct { ID string; Payload string }\n','codec/codec.go':'package codec\nfunc Encode(s string) string { return "fg:"+s }\n'}), 'v1.1.0':({}, {'protocol.go':'package fleetgate\ntype Packet struct { ID string; Payload string }\n'})},
'codec': {'v1.0.0':({}, {'codec.go':'package codec\nfunc Encode(s string) string { return "fg:"+s }\n'}), 'v1.1.0':({}, {'codec.go':'package codec\nfunc Encode(s string) string { return "fg:"+s }\nfunc Decode(s string) string { if len(s)>=3 { return s[3:] }; return s }\n'})},
'sdk': {'v1.0.0':({'': 'v1.0.0'}, {'sdk.go':'package sdk\nimport "example.com/fleetgate"\nfunc Name(p fleetgate.Packet) string { return p.ID }\n'}), 'v1.1.0':({'': 'v1.0.0','codec':'v1.0.0'}, {'sdk.go':'package sdk\nimport ("example.com/fleetgate"; "example.com/fleetgate/codec")\nfunc Name(p fleetgate.Packet) string { return codec.Encode(p.ID) }\n'})},
'linux': {'v1.0.0':({'':'v1.0.0','sdk':'v1.0.0'}, {'linux.go':'package linux\nimport ("example.com/fleetgate/codec"; "example.com/fleetgate/sdk"; "example.com/fleetgate")\nfunc Payload(p fleetgate.Packet) string { return codec.Encode(sdk.Name(p)) }\n'})},
'simulator': {'v1.0.0':({'':'v1.0.0','codec':'v1.0.0'}, {'sim.go':'package simulator\nimport ("example.com/fleetgate"; "example.com/fleetgate/codec")\nfunc Payload(p fleetgate.Packet) string { return codec.Encode(p.Payload) }\n'})},
'gateway': {'v1.0.0':({'':'v1.0.0','codec':'v1.1.0','linux':'v1.0.0','simulator':'v1.0.0'}, {'gateway.go':'package gateway\nimport ("example.com/fleetgate"; "example.com/fleetgate/codec"; "example.com/fleetgate/linux"; "example.com/fleetgate/simulator")\nfunc Route(p fleetgate.Packet) string { return codec.Decode(linux.Payload(p))+simulator.Payload(p) }\n'})},
'cli': {'v1.0.0':({'gateway':'v1.0.0','sdk':'v1.1.0'}, {'cli.go':'package cli\nimport ("example.com/fleetgate/gateway"; "example.com/fleetgate/sdk"; "example.com/fleetgate")\nfunc Run(p fleetgate.Packet) string { return gateway.Route(p)+sdk.Name(p) }\n'})}}
def path(n): return base+('/'+n if n else '')
def gomod(n, deps):
 s='module '+path(n)+'\n\ngo 1.23.0\n'
 if deps: s+='\nrequire (\n'+''.join('\t'+path(k)+' '+v+'\n' for k,v in deps.items())+')\n'
 return s
for n,vs in mods.items():
 for v,(deps,files) in vs.items():
  target=P/path(n)/'@v'; target.mkdir(parents=True,exist_ok=True)
  (target/(v+'.mod')).write_text(gomod(n,deps)); (target/(v+'.info')).write_text(json.dumps({'Version':v,'Time':'2024-01-01T00:00:00Z'}))
  with zipfile.ZipFile(target/(v+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
   for f,data in {'go.mod':gomod(n,deps),**files}.items():
    info=zipfile.ZipInfo(path(n)+'@'+v+'/'+f, (2024,1,1,0,0,0)); info.external_attr=0o644<<16; z.writestr(info,data)
  (target/'list').write_text('\n'.join(vs)+'\n')
for n in mods:
 v=list(mods[n])[-1]; deps,files=mods[n][v]; d=W/(n or 'protocol'); d.mkdir(parents=True,exist_ok=True); (d/'go.mod').write_text(gomod(n,deps))
 for f,data in files.items():
  p=d/f; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(data)
(W/'go.work').write_text('go 1.23.0\n\nuse (\n'+''.join('\t./'+(n or 'protocol')+'\n' for n in mods)+')\n')
for p in pathlib.Path('/build').rglob('*'): os.utime(p,(1704067200,1704067200),follow_symlinks=False)
