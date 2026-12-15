#!/bin/sh
set -eu
python3 - <<'PY'
import hashlib,json,os,subprocess,tarfile,tempfile
m=json.load(open('/app/manifest.json'))
entries=[]
with tempfile.TemporaryDirectory() as d:
 archive=d+'/data.tar'
 with open(archive,'wb') as f: subprocess.run(['dpkg-deb','--fsys-tarfile','/app/release.deb'],stdout=f,check=True)
 with tarfile.open(archive) as t:
  for item in t:
   p=item.name.removeprefix('./').rstrip('/')
   if p in ('', '.'): continue
   exports=[]; target=None; sha=None
   if item.isfile():
    kind='file'; data=t.extractfile(item).read(); sha=hashlib.sha256(data).hexdigest()
    if p in m['binaries']:
     f=d+'/bin'; open(f,'wb').write(data)
     raw=subprocess.check_output(['go','version','-m',f],text=True)
     exports=sorted(x.strip() for x in raw.splitlines() if x.strip().startswith(('mod\t','dep\t')))
   elif item.isdir(): kind='directory'
   elif item.issym(): kind='symlink'; target=item.linkname
   else: raise ValueError('unexpected package member')
   entries.append(dict(path=p,type=kind,mode=format(item.mode,'04o'),target=target,exports=exports,sha256=sha))
entries.sort(key=lambda x:x['path'])
components=[dict(path=e['path'],version=m['version'],exports=e['exports']) for e in entries if e['path'] in m['binaries']]
b=json.dumps(dict(version=m['version'],components=components),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
with open('/app/answer.json','w') as f: json.dump(dict(entries=entries,metadata_sha256=hashlib.sha256(b).hexdigest()),f)
PY
