#!/bin/sh
set -eu
python3 - <<'PY'
import json, hashlib, pathlib
from collections import defaultdict
D=pathlib.Path('/app/corpus')
def compact(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def encode(x): return compact(x)+b'\n'
seen={}
for f in sorted(D.glob('shard-*.jsonl')):
 for line in f.read_bytes().splitlines():
  e=json.loads(line); old=seen.setdefault(e['id'],e)
  assert old==e
attempts={}
for e in seen.values():
 k=(e['package'],e['test'],e['attempt'])
 if e['kind']=='finish': attempts[k]={x:e[x] for x in ('package','test','attempt','shard','status','duration_ms')}
rows=[attempts[k] for k in sorted(attempts)]
files={'attempts.jsonl':b''.join(encode(x) for x in rows)}
groups=defaultdict(list)
for r in rows: groups[r['package'],r['test']].append(r)
cases=[]
for (p,t),rs in sorted(groups.items()):
 cases.append(dict(package=p,test=t,status=rs[-1]['status'],attempts=len(rs),duration_ms=sum(r['duration_ms'] for r in rs)))
total=sum(r['duration_ms'] for r in rows)
fails=sum(c['status']=='fail' for c in cases); cancels=sum(c['status']=='cancel' for c in cases)
files['report.json']=encode(dict(duration_ms=total,tests=len(cases),failures=fails,cancelled=cancels,cases=cases))
def sec(n): return f'{n//1000}.{n%1000:03d}'
def esc(s): return s.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('"','&quot;')
xml=['<?xml version="1.0" encoding="UTF-8"?>',f'<testsuites tests="{len(cases)}" failures="{fails}" skipped="{cancels}" time="{sec(total)}">']
for c in cases:
 body={'pass':'','fail':'<failure/>','cancel':'<skipped/>'}[c['status']]
 xml.append(f'  <testcase classname="{esc(c["package"])}" name="{esc(c["test"])}" time="{sec(c["duration_ms"])}">{body}</testcase>')
xml.append('</testsuites>')
files['junit.xml']=('\n'.join(xml)+'\n').encode()
inputs=[dict(path=f.name,sha256=sha(f.read_bytes())) for f in sorted(D.glob('shard-*.jsonl'))]
shards=[]
for s in map(str,range(4)):
 rr=[r for r in rows if r['shard']==s]
 shards.append(dict(shard=s,attempts=len(rr),duration_ms=sum(r['duration_ms'] for r in rr)))
files['manifest.json']=encode(dict(schema='pulse/v1',inputs=inputs,shards=shards))
files['SHA256SUMS']=''.join(f'{sha(files[p])}  {p}\n' for p in sorted(files)).encode()
entries=[dict(path=p,type='file',mode='0644',sha256=sha(files[p])) for p in sorted(files)]
pathlib.Path('/app/answer.json').write_bytes(encode(dict(entries=entries,metadata_sha256=sha(compact(entries)))))
PY
