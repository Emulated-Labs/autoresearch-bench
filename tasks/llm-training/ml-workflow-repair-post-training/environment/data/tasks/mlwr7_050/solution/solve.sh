#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json, glob, re
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
names=('max_words','keyword','no_digits','lowercase')
total={t:0 for t in names}; passed={t:0 for t in names}; good=0; considered=0
for path in sorted(glob.glob('/app/convs/*.json')):
    active={}; seen=False; ok=True
    for turn in json.load(open(path,encoding='utf8'))['turns']:
        for d in turn['directives']:
            if d['op']=='revoke': active.pop(d['type'],None)
            else: active[d['type']]=d.get('value',True)
        if not active: continue
        seen=True
        s=turn['assistant'][-1]['text']
        for t,v in active.items():
            if t=='max_words': result=len(s.split())<=v
            elif t=='keyword': result=re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',s,re.IGNORECASE) is not None
            elif t=='no_digits': result=not any(c.isdecimal() for c in s)
            else: result=s==s.lower()
            total[t]+=1; passed[t]+=result; ok &= result
    if seen: considered+=1; good+=ok
def fmt(a,b):
    with localcontext() as c:
        c.prec=30
        return str((Decimal(a)/Decimal(b)).quantize(Decimal('0.0001'),rounding=ROUND_HALF_EVEN))
out={'per_type':{t:fmt(passed[t],total[t]) for t in names},'conversation_strict':fmt(good,considered)}
with open('/app/out/retention.json','w',encoding='utf8') as f: json.dump(out,f); f.write('\n')
PY
