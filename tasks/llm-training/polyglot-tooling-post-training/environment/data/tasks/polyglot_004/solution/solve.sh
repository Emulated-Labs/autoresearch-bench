#!/bin/sh
set -eu
python3 - <<'PY'
import json,os,subprocess,tempfile,shutil
base='/app/fleetgate'; env=dict(os.environ,GOWORK='off',GOSUMDB='off',GOPROXY='file:///opt/proxy')
out=[]
with tempfile.TemporaryDirectory() as tmp:
 for case in ['cli','gateway','linux','simulator']:
  d=tmp+'/'+case; shutil.copytree(base+'/'+case,d)
  def run(*args): return subprocess.check_output(args,cwd=d,env=env,text=True)
  run('go','mod','edit','-require=example.com/fleetgate@v1.1.0')
  if case=='linux': run('go','mod','edit','-require=example.com/fleetgate/codec@v1.0.0')
  run('go','mod','tidy')
  rows=run('go','list','-m','all').splitlines()[1:]
  packages=[]
  for row in rows:
   name,version=row.split()
   data=json.loads(run('go','mod','download','-json',name+'@'+version))
   packages.append({'name':name,'version':version,'source':'proxy','integrity':data['Sum']})
  out.append({'case':case,'packages':sorted(packages,key=lambda x:x['name'])})
with open('/app/answer.json','w') as f: json.dump({'cases':out},f,separators=(',',':'))
PY
