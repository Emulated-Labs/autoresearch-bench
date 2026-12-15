#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json,struct,math,pathlib
base=pathlib.Path('/app/tfjs'); manifest=json.loads((base/'model.json').read_text()); meta={}; data=bytearray()
for g in manifest['weightsManifest']:
 raw=b''.join((base/p).read_bytes() for p in g['paths']); pos=0
 for w in g['weights']:
  n=math.prod(w['shape']); q=w.get('quantization'); typ=q['dtype'] if q else w['dtype']; code={'uint8':'B','float16':'e','float32':'f'}[typ]; sz={'uint8':1,'float16':2,'float32':4}[typ]*n
  vals=struct.unpack_from('<'+str(n)+code,raw,pos);pos+=sz
  if typ=='uint8': vals=[v*q['scale']+q['min'] for v in vals]
  start=len(data);data.extend(struct.pack('<'+str(n)+'f',*vals));name=w['name'].removesuffix(':0').replace('/','.');meta[name]={'dtype':'F32','shape':w['shape'],'data_offsets':[start,len(data)]}
header=json.dumps(meta,separators=(',',':')).encode();header+=b' '*((-len(header))%8)
with open('/app/out/weights.safetensors','wb') as f: f.write(struct.pack('<Q',len(header)));f.write(header);f.write(data)
PY
