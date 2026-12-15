import hashlib,json,pathlib,shutil,sys,tarfile
archive,manifest,prefix=map(pathlib.Path,sys.argv[1:])
m=json.loads(manifest.read_text())
prefix.mkdir(parents=True,exist_ok=True)
with tarfile.open(archive) as t:
 for c in m['components']:
  f=t.extractfile(c['path'])
  if f is None: raise ValueError(c['path'])
  data=f.read()
  if hashlib.sha256(data).hexdigest()!=c['sha256']: raise ValueError('checksum mismatch')
  dest=prefix/pathlib.Path(c['path']).name
  dest.write_bytes(data); dest.chmod(0o755)
