import json, os, pathlib, zipfile
P=pathlib.Path('/build/out'); base='example.org/flow/'
names=['core','storage','sdk','scheduler','server','cli','plugin-http','plugin-file','generator']
deps={'core': [], 'storage':['core'], 'sdk':['core'], 'scheduler':['core','storage'], 'server':['scheduler','sdk'], 'cli':['server','sdk'], 'plugin-http':['sdk','storage'], 'plugin-file':['sdk','storage'], 'generator':['sdk']}
for i,name in enumerate(names):
 for vi,ver in enumerate(['v1.0.0','v1.1.0']):
  mod=base+name
  req={base+d:('v1.1.0' if vi and (i+len(d))%2 else 'v1.0.0') for d in deps[name]}
  gomod='module '+mod+'\n\ngo 1.23\n'+''.join('\nrequire '+k+' '+v+'\n' for k,v in req.items())
  imports='\n'.join('    "'+k+'"' for k in req)
  calls=''.join(' + '+k.rsplit('/',1)[-1].replace('-','')+'.Name()' for k in req)
  pkg=name.replace('-','')
  src='package '+pkg+'\n'
  if imports: src+='\nimport (\n'+imports+'\n)\n'
  src+='\nfunc Name() string { return "'+name+'@'+ver+'"'+calls+' }\n'
  out=P/'proxy'/mod/'@v'; out.mkdir(parents=True,exist_ok=True)
  with zipfile.ZipFile(out/(ver+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
   for n,data in [('go.mod',gomod),(name+'.go',src)]:
    info=zipfile.ZipInfo(mod+'@'+ver+'/'+n, date_time=(2020,1,1,0,0,0)); info.compress_type=zipfile.ZIP_DEFLATED; z.writestr(info,data)
  if vi==0:
   (out/(ver+'.mod')).write_text(gomod)
   (out/(ver+'.info')).write_text(json.dumps({'Version':ver,'Time':'2020-01-01T00:00:00Z'})+'\n')
 (out/'list').write_text('v1.0.0\n')
for name in ['server','cli','plugin-http','plugin-file','generator']:
 d=P/'consumers'/name; d.mkdir(parents=True)
 (d/'go.mod').write_text('module consumer.example/'+name+'\n\ngo 1.23\n\nrequire '+base+name+' v1.1.0\n')
 (d/'main.go').write_text('package main\nimport _ "'+base+name+'"\nfunc main() {}\n')
for p in P.rglob('*'):
 os.utime(p,(1577836800,1577836800),follow_symlinks=False)
