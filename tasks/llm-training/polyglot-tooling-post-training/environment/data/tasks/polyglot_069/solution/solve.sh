#!/bin/sh
set -eu
python3 - <<'PY'
import os, pathlib, tempfile, subprocess, json, hashlib, shutil
p=pathlib.Path('/app/proxy'); cases=[]
proxy_tmp=tempfile.TemporaryDirectory(); base=pathlib.Path(proxy_tmp.name); repaired=base/'proxy'; shutil.copytree(p,repaired)
def versions(module):
 return (p/'example.com/field'/module/'@v'/'list').read_text().split()
def release(module):
 return versions(module)[-1]
metadata=repaired/'example.com/field/windowsadapter/@v'/(release('windowsadapter')+'.mod')
metadata.chmod(0o644); original=metadata.read_text()
consumer=base/'probe'; consumer.mkdir(); adapter='example.com/field/windowsadapter'
(consumer/'main.go').write_text('package main\nimport _ "'+adapter+'"\nfunc main() {}\n')
for candidate in reversed(versions('hardware')):
 metadata.write_text(original+'\nrequire example.com/field/hardware '+candidate+'\n')
 (consumer/'go.sum').unlink(missing_ok=True)
 (consumer/'go.mod').write_text('module consumer.invalid/probe\n\ngo 1.23\nrequire '+adapter+' '+release('windowsadapter')+'\n')
 env=dict(os.environ,GOWORK='off',GOOS='windows',GOARCH='amd64',CGO_ENABLED='0',GOPROXY='file://'+str(repaired),GOSUMDB='off',GOMODCACHE=str(base/('cache-'+candidate)))
 result=subprocess.run(['go','build','-mod=mod','-tags=hardware','-o',str(base/'probe.exe'),'.'],cwd=consumer,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 if result.returncode==0: break
else: raise RuntimeError('no compatible hardware release')
for cid,mod,goos,tag in [('linux','linuxadapter','linux',''),('simulator','simulator','linux',''),('windows','windowsadapter','windows',''),('windows-hardware','windowsadapter','windows','hardware')]:
 with tempfile.TemporaryDirectory() as tmp:
  d=pathlib.Path(tmp); name='example.com/field/'+mod
  (d/'go.mod').write_text('module consumer.invalid/main\n\ngo 1.23\n\nrequire '+name+' '+release(mod)+'\n')
  (d/'main.go').write_text('package main\nimport _ "'+name+'"\nfunc main() {}\n')
  env=dict(os.environ,GOWORK='off',GOOS=goos,GOARCH='amd64',CGO_ENABLED='0',GOPROXY='file://'+str(repaired),GOSUMDB='off',GOMODCACHE=str(base/'resolved-cache'))
  cmd=['go','list','-mod=mod','-deps','-json']+(['-tags='+tag] if tag else [])+['.']
  data=subprocess.check_output(cmd,cwd=d,env=env,text=True); decoder=json.JSONDecoder(); pos=0; packages=[]
  while pos<len(data):
   while pos<len(data) and data[pos].isspace(): pos+=1
   if pos==len(data): break
   obj,pos=decoder.raw_decode(data,pos); m=obj.get('Module')
   if not m or m.get('Main'): continue
   path=m['Path']; version=m['Version']; archive=p/path/'@v'/(version+'.zip')
   packages.append(dict(name=obj['ImportPath'],version=version,source='proxy',integrity='sha256:'+hashlib.sha256(archive.read_bytes()).hexdigest()))
  packages.sort(key=lambda x:x['name']); cases.append(dict(case=cid,packages=packages))
pathlib.Path('/app/answer.json').write_text(json.dumps(dict(cases=cases),separators=(',',':'))+'\n')
PY
