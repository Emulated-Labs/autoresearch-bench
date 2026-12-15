#!/bin/sh
set -eu
python3 - <<'PY'
import json,re
from pathlib import Path
root=Path('/app/repo/packages')
packages=[]; edges=[]
for f in root.glob('*/package.json'):
    m=json.loads(f.read_text()); name=m['name']; packages.append(name)
    source=(f.parent/'index.js').read_text()
    imports=set(re.findall(r"from ['\"](@folio/[^'\"]+)['\"]",source))
    if name=='@folio/renderer':
        imports.remove('@folio/theme')
        imports.add('@folio/theme-api')
    edges.extend([name,x] for x in imports)
packages.sort();edges.sort();order=[]
while len(order)<len(packages):
    order.append(min(x for x in packages if x not in order and all(d in order for a,d in edges if a==x)))
Path('/app/answer.json').write_text(json.dumps({'packages':packages,'ownership':{'normalizeTheme':'@folio/theme-api'},'public_edges':edges,'build_order':order},indent=2)+'\n')
PY
