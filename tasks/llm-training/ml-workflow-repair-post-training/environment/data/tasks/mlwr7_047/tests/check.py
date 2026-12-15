import json, os, pathlib, shutil, stat, subprocess, tempfile
from pathlib import Path

def verify():
 root=Path('/app/out/ckpt')
 if not stat.S_ISDIR(root.lstat().st_mode): raise ValueError('checkpoint is not a directory')
 count=0; size=0
 for current,dirs,files in os.walk(root,followlinks=False):
  for name in dirs+files:
   p=Path(current)/name; s=p.lstat(); count+=1; size+=s.st_size
   if not (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)): raise ValueError('non-regular entry')
   if s.st_nlink!=1 and stat.S_ISREG(s.st_mode): raise ValueError('linked file')
   if count>1000 or size>25000000: raise ValueError('checkpoint too large')
 with tempfile.TemporaryDirectory(prefix='checkpoint-') as td:
  dest=Path(td)/'ckpt'; shutil.copytree(root,dest,symlinks=False)
  os.chmod(td,0o755)
  for current,dirs,files in os.walk(dest):
   os.chmod(current,0o755)
   for name in files: os.chmod(Path(current)/name,0o644)
  proc=subprocess.run(['python3','/tmp/inspect_checkpoint.py',str(dest)],capture_output=True,timeout=60,user=65534,group=65534,extra_groups=[],env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','JAX_PLATFORMS':'cpu'},check=False)
  if proc.returncode: raise ValueError('restore failed: '+proc.stderr.decode(errors='replace')[-1000:])
  got=json.loads(proc.stdout)
  expected=json.loads(Path('/tests/expected.json').read_text())
  if got!=expected: raise ValueError('leaf paths, dtypes, shapes, or values differ')
try:
 verify(); result=1; message='checkpoint matches'
except Exception as exc:
 result=0; message=str(exc)
print(message,flush=True)
for name,data in [('reward.json',json.dumps({'reward':result})),('reward.txt',str(result)),('report.json',json.dumps({'reward':result,'message':message}))]:
 p=Path('/logs/verifier')/name
 try:
  if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
  else: p.unlink(missing_ok=True)
  p.write_text(data)
 except Exception as exc: print('report error:',exc,flush=True)
