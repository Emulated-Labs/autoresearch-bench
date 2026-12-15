#!/bin/bash
set -eu
mkdir -p /app/out
/usr/bin/python3 - <<'PY'
import json, unicodedata, icu

def transform(s, loc):
    if loc == 'ja-JP':
        chunks=[]; run=''
        for c in s:
            if 0xff01 <= ord(c) <= 0xffef:
                chunks.append(unicodedata.normalize('NFKC', run)); run=''; chunks.append(c)
            else: run+=c
        chunks.append(unicodedata.normalize('NFKC',run)); s=''.join(chunks)
    else: s=unicodedata.normalize('NFKC',s)
    remove={0x200b,0x200c,0x200d,0x2060,0xfeff}
    if loc in ('hi-IN','fa-IR'): remove -= {0x200c,0x200d}
    if loc=='ar-SA': remove |= {0x640,0x670} | set(range(0x64b,0x660))
    digits={chr(start+i):str(i) for start in (0x660,0x6f0,0x966,0xe50) for i in range(10)}
    s=''.join(digits.get(c,c) for c in s if ord(c) not in remove)
    s=str(icu.UnicodeString(s).toLower(icu.Locale(loc.replace('-','_'))))
    return ' '.join(s.split())
with open('/app/utterances.jsonl',encoding='utf8') as src, open('/app/out/normalized.jsonl','w',encoding='utf8') as dst:
    for line in src:
        row=json.loads(line)
        dst.write(json.dumps({'id':row['id'],'text':transform(row['text'],row['locale'])},ensure_ascii=False,separators=(',',':'))+'\n')
PY
