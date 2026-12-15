import io,json,os,tarfile
from pathlib import Path
root=Path('.')
meta=b'{"name":"strata","plugins":["aws","azure"],"version":"2.4.0"}\n'
files={'bin/strata':(Path('build/strata').read_bytes(),0o755),'share/strata/release.json':(meta,0o644)}
for folder in ('completions','docs'):
 for f in sorted((root/'generated'/folder).iterdir()): files['share/strata/'+folder+'/'+f.name]=(f.read_bytes(),0o644)
with tarfile.open('dist/strata-2.4.0.tar','w',format=tarfile.USTAR_FORMAT) as tar:
 for name,(content,mode) in sorted(files.items()):
  info=tarfile.TarInfo(name);info.mode=mode;info.size=len(content);info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';tar.addfile(info,io.BytesIO(content))
 info=tarfile.TarInfo('bin/st');info.type=tarfile.SYMTYPE;info.linkname='strata';info.mode=0o777;info.mtime=0;tar.addfile(info)
