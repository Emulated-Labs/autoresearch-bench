#!/bin/sh
set -eu
python3 - <<'PY'
import csv, json, pathlib
root=pathlib.Path('/app')
labels=json.loads((root/'annotations.json').read_text())
def boundaries(points,n):
 return [0]+[p for p in points if p!=n]+[n]
def f1(truth,pred):
 if not truth and not pred: return 1.0
 pairs=sorted((abs(t-p),p,t) for t in truth for p in pred if abs(t-p)<=5)
 used_t=set(); used_p=set()
 for _,p,t in pairs:
  if t not in used_t and p not in used_p: used_t.add(t); used_p.add(p)
 return 2*len(used_t)/(len(truth)+len(pred))
def cover(truth,pred,n):
 a=boundaries(truth,n); b=boundaries(pred,n)
 result=0
 for l,r in zip(a,a[1:]):
  best=0
  for x,y in zip(b,b[1:]):
   intersection=max(0,min(r,y)-max(l,x))
   best=max(best,intersection/((r-l)+(y-x)-intersection))
  result+=(r-l)*best
 return result/n
out={}
for path in sorted((root/'detections').glob('*.json')):
 detections=json.loads(path.read_text()); fs=[]; cs=[]
 for sid,annotators in labels.items():
  n=sum(1 for _ in open(root/'series'/f'{sid}.csv'))-1
  pred=[p for p in detections[sid] if p!=n]
  truth=[[p for p in a if p!=n] for a in annotators]
  fs.append(max(f1(a,pred) for a in truth))
  cs.append(sum(cover(a,pred,n) for a in truth)/len(truth))
 out[path.stem]={'mean_f1':f'{sum(fs)/len(fs):.4f}', 'mean_covering':f'{sum(cs)/len(cs):.4f}'}
(root/'out').mkdir(exist_ok=True)
(root/'out'/'cpd.json').write_text(json.dumps(out,sort_keys=True)+'\n')
PY
