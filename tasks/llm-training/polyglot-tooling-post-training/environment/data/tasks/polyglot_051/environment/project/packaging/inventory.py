import hashlib,json,sys,tarfile
with tarfile.open(sys.argv[1]) as t:
 entries=[];meta=None
 for m in sorted(t.getmembers(),key=lambda x:x.name):
  e={'path':m.name,'type':'symlink' if m.issym() else 'file','mode':format(m.mode,'04o')}
  if m.issym(): e['target']=m.linkname
  else:
   b=t.extractfile(m).read();e['sha256']=hashlib.sha256(b).hexdigest()
   if m.name.startswith('bin/'):e['exports']=[m.name.split('/')[-1]]
   if m.name=='share/strata/release.json':meta=hashlib.sha256(b).hexdigest()
  entries.append(e)
 print(json.dumps({'entries':entries,'metadata_sha256':meta},sort_keys=True,indent=2))
