#!/bin/sh
set -eu
cd /app
python3 - <<'PY'
import csv,json,subprocess,pathlib,re

def run(*a,check=True): return subprocess.run(a,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=check)
def jstream(s):
 dec=json.JSONDecoder(); out=[]
 while s.strip():
  s=s.lstrip(); obj,n=dec.raw_decode(s); out.append(obj); s=s[n:]
 return out
p=pathlib.Path('main.go'); original=p.read_text(); initial=pathlib.Path('go.mod').read_text()
vs=run('go','list','-m','-versions','example.org/stationdb/v2').stdout.split()[1:]
base=re.search(r'example.org/stationdb/v2 (v\S+)',initial).group(1)
for v in vs:
 if '-' in v or tuple(map(int,v[1:].split('.'))) < tuple(map(int,base[1:].split('.'))): continue
 pathlib.Path('go.mod').write_text(initial); p.write_text(original)
 if run('go','get','example.org/stationdb/v2@'+v,check=False).returncode: continue
 modules=jstream(run('go','list','-m','-json','all').stdout)
 invalid=False
 for m in modules:
  if m.get('Main'): continue
  q=run('go','list','-m','-retracted','-json',m['Path']+'@'+m['Version'],check=False)
  if q.returncode or json.loads(q.stdout).get('Retracted') or '-' in m['Version']: invalid=True; break
 if invalid: continue
 for code in (original,original.replace('unitfmt.Time(', 'unitfmt.Clock(')):
  p.write_text(code)
  if run('go','build','-o','/tmp/tidewatch','.',check=False).returncode: continue
  rows=list(csv.DictReader(open('stations.csv')))
  if all(run('/tmp/tidewatch',r['longitude']).stdout.strip()==r['expected'] for r in rows): break
 else: continue
 run('go','mod','download')
 modules=jstream(run('go','list','-m','-json','all').stdout)
 entries=[{'name':m['Path'],'version':m['Version'],'source':'file:///opt/goproxy','integrity':json.loads(run('go','mod','download','-json',m['Path']+'@'+m['Version']).stdout)['Sum']} for m in modules if not m.get('Main')]
 entries.sort(key=lambda x:x['name'])
 pathlib.Path('answer.json').write_text(json.dumps({'cases':[{'case':'default','packages':entries}]})+'\n')
 break
else: raise SystemExit('no valid selection')
PY
