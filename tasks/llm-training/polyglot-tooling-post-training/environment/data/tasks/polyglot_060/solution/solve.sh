#!/bin/sh
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp -a /app/repo "$scratch/repo"
cp -a /app/consumers "$scratch/consumers"
chmod -R u+w "$scratch/repo" "$scratch/consumers"
export SCRATCH_DIR="$scratch"
python3 - <<'PYTHON'
import json, os
root=os.environ['SCRATCH_DIR']+'/repo'
mp=root+'/packages/device/package.json'; lp=root+'/package-lock.json'
manifest=json.load(open(mp)); lock=json.load(open(lp)); version=lock['packages']['packages/core']['version']
manifest['dependencies']['@ably/pubsub-core']=version
lock['packages']['packages/device']['dependencies']['@ably/pubsub-core']=version
for path,data in [(mp,manifest),(lp,lock)]:
    with open(path,'w') as f: json.dump(data,f,indent=2); f.write('\n')
PYTHON
mkdir -p "$scratch/consumers/archives"
npm pack "$scratch/repo/packages/core" --ignore-scripts --pack-destination "$scratch/consumers/archives" --silent >/dev/null
npm pack "$scratch/repo/packages/device" --ignore-scripts --pack-destination "$scratch/consumers/archives" --silent >/dev/null
mv "$scratch/consumers/archives/ably-pubsub-core-"*.tgz "$scratch/consumers/archives/core.tgz"
mv "$scratch/consumers/archives/ably-pubsub-device-"*.tgz "$scratch/consumers/archives/device.tgz"
python3 - <<'PYTHON'
import base64, hashlib, json, os
base=os.environ['SCRATCH_DIR']; root=base+'/repo'; p=json.load(open(root+'/package-lock.json'))['packages']
def locate(parent, name):
    d='' if parent.startswith('packages/') else parent
    while True:
        k=(d+'/' if d else '')+'node_modules/'+name
        if k in p: return k
        if not d: raise ValueError((parent,name))
        d=d.rsplit('/node_modules/',1)[0] if '/node_modules/' in d else ''
def graph(roots):
    todo=list(roots); seen=set(); records=[]; entries={}
    while todo:
        k=todo.pop()
        if p[k].get('link'): k=p[k]['resolved']
        if k in seen: continue
        seen.add(k); v=p[k]
        if k.startswith('packages/'):
            manifest=json.load(open(root+'/'+k+'/package.json'))
            b=json.dumps(manifest,sort_keys=True,separators=(',', ':'),ensure_ascii=False).encode()
            source='workspace:'+k; integrity='sha256-'+hashlib.sha256(b).hexdigest(); name=manifest['name']
            archive='device.tgz' if k=='packages/device' else 'core.tgz'
            data=open(base+'/consumers/archives/'+archive,'rb').read()
            entry={field:manifest[field] for field in ('version','dependencies','peerDependencies','peerDependenciesMeta','engines') if field in manifest}
            entry['resolved']='file:../archives/'+archive
            entry['integrity']='sha512-'+base64.b64encode(hashlib.sha512(data).digest()).decode()
            entries['node_modules/'+name]=entry
        else:
            source=v['resolved']; integrity=v['integrity']; name=k.split('node_modules/')[-1]
            entries[k]=v
        records.append(dict(name=name,version=v['version'],source=source,integrity=integrity))
        deps=dict(v.get('dependencies',{})); deps.update(v.get('optionalDependencies',{}))
        for dep in deps: todo.append(locate(k,dep))
    return sorted(records,key=lambda x:(x['name'],x['version'],x['source'],x['integrity'])),entries
cases=[]
for case,roots in [('device',['packages/device']),('device-react',['packages/device','node_modules/react','node_modules/react-dom'])]:
    records,entries=graph(roots)
    path=base+'/consumers/'+case
    manifest=json.load(open(path+'/package.json'))
    entries['']={k:manifest[k] for k in ('name','version','dependencies')}
    lock={'name':manifest['name'],'version':manifest['version'],'lockfileVersion':3,'requires':True,'packages':dict(sorted(entries.items()))}
    with open(path+'/package-lock.json','w') as f: json.dump(lock,f,indent=2); f.write('\n')
    cases.append({'case':case,'packages':records})
with open('/app/answer.json','w') as f: json.dump({'cases':cases},f,sort_keys=True,separators=(',',':'))
PYTHON
