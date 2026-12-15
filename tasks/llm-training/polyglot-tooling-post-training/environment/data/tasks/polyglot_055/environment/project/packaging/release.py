#!/usr/bin/python3
import gzip, hashlib, io, json, os, pathlib, subprocess, tarfile
root=pathlib.Path(__file__).resolve().parent.parent
os.chdir(root)
manifest=json.loads(pathlib.Path('packaging/release.json').read_text())
pathlib.Path('build').mkdir(exist_ok=True); pathlib.Path('dist').mkdir(exist_ok=True)
env=dict(os.environ, CGO_ENABLED='0', GOOS='linux', GOARCH='amd64', GOWORK='off')
for module,name in [('cli','lantern'),('credential','lantern-credential')]:
 subprocess.run(['go','build','-trimpath','-buildvcs=false','-ldflags=-buildid=','-o',str(root/'build'/name),'.'],cwd=root/module,env=env,check=True)
items={}
for entry in manifest['entries']:
 data=pathlib.Path(entry['source']).read_bytes()
 items[entry['path']]=(data,0o755 if entry['kind']=='binary' else 0o644)
for name in list(items):
 parent=pathlib.PurePosixPath(name).parent
 while str(parent)!='.':
  items.setdefault(str(parent),(None,0o755));parent=parent.parent
with open('dist/lantern-linux-amd64.tar.gz','wb') as raw:
 with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
  with tarfile.open(fileobj=gz,mode='w',format=tarfile.USTAR_FORMAT) as tar:
   for path,(data,mode) in sorted(items.items()):
    info=tarfile.TarInfo(path);info.mode=mode;info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
    if data is None:info.type=tarfile.DIRTYPE;tar.addfile(info)
    else:info.size=len(data);tar.addfile(info,io.BytesIO(data))
sha=hashlib.sha256(pathlib.Path('dist/lantern-linux-amd64.tar.gz').read_bytes()).hexdigest()
pathlib.Path('dist/SHA256SUMS').write_text(sha+'  lantern-linux-amd64.tar.gz\n')
