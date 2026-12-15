#!/bin/sh
set -eu
cd /app/suite
python3 - <<'PY'
import json, sys, tempfile, subprocess
from pathlib import Path
sys.path.insert(0,'generator')
import legacy
cfg=json.loads(Path('generator/v1.json').read_text())
rows=[]
with tempfile.TemporaryDirectory() as d:
 converted=Path(d)/'v2.json'
 subprocess.run(['python3','generator/convert.py','generator/v1.json',str(converted)],check=True)
 for target in sorted(cfg['targets']):
  for case in ('aliases','base','fields'):
   schema_path=Path('schemas')/(target+'-'+case+'.json')
   schema=json.loads(schema_path.read_text())
   old=Path(d)/'old.json'; new=Path(d)/'new.json'
   subprocess.run(['python3','generator/legacy.py','generator/v1.json',str(schema_path),str(old)],check=True)
   subprocess.run(['python3','generator/engine.py',str(converted),str(schema_path),str(new)],check=True)
   a=json.loads(old.read_text()); b=json.loads(new.read_text())
   profile=legacy.profile(cfg,schema); profile['features'].sort()
   rows.append(dict(target=target,case=case,legacy=a,converted=b,retained=profile,compatible=a==b))
Path('/app/answer.json').write_text(json.dumps(rows,indent=2)+'\n')
PY
