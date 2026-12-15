#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import glob, json, io, os
import fastavro
from fastavro import schemaless_reader, schemaless_writer
from fastavro._read_common import SchemaResolutionError
schema=json.load(open('/app/reader.avsc'))
def convert(x):
 if isinstance(x,bytes): return x.hex()
 if isinstance(x,list): return [convert(v) for v in x]
 if isinstance(x,dict): return {k:convert(v) for k,v in x.items()}
 return x
with open('/app/out/resolved.jsonl','w',encoding='utf8') as out, open('/app/out/rejected.txt','w') as bad:
 for path in sorted(glob.glob('/app/logs/*.avro')):
  with open(path,'rb') as f:
   r=fastavro.reader(f,return_record_name=True)
   writer_schema=r.writer_schema
   for i,record in enumerate(r):
    buf=io.BytesIO(); schemaless_writer(buf,writer_schema,record); buf.seek(0)
    try: value=schemaless_reader(buf,writer_schema,schema)
    except SchemaResolutionError:
     bad.write(f'{os.path.basename(path)}:{i}\n'); continue
    value={f['name']:value[f['name']] for f in schema['fields']}
    out.write(json.dumps(convert(value),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
PY
