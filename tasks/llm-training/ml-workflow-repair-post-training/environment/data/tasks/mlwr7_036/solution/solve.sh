#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import json, glob, math
out=[]
for path in sorted(glob.glob('/app/doctr/page_*.json')):
    num=int(path.rsplit('_',1)[1][:-5])
    page=json.load(open(path))['pages'][0]
    h,w=page['dimensions']
    words=[]
    for block in page['blocks']:
        for line in block['lines']:
            for word in line['words']:
                if word['confidence'] < .3: continue
                (x1,y1),(x2,y2)=word['geometry']
                words.append((x1*w,y1*h,x2*w,y2*h,word['value']))
    a,b=w/3,2*w/3
    intervals=sorted((max(a,x1),min(b,x2)) for x1,_,x2,_,_ in words if x2>a and x1<b)
    spans=[]
    for l,r in intervals:
        if spans and l<=spans[-1][1]: spans[-1]=(spans[-1][0],max(r,spans[-1][1]))
        else: spans.append((l,r))
    gaps=[]; prev=a
    for l,r in spans+[(b,b)]:
        if l-prev>=.04*w and any(v[2]<=prev for v in words) and any(v[0]>=l for v in words): gaps.append((prev,l))
        prev=max(prev,r)
    split=None
    if gaps:
        gap=min(gaps,key=lambda t:(-(t[1]-t[0]),t[0])); split=sum(gap)/2
    for col in range(2 if split is not None else 1):
        ids=[i for i,v in enumerate(words) if split is None or (v[0]>=split)==bool(col)]
        parent={i:i for i in ids}
        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]; i=parent[i]
            return i
        for ai,i in enumerate(ids):
            u=words[i]
            for j in ids[ai+1:]:
                v=words[j]
                if min(u[3],v[3])-max(u[1],v[1])>=.5*min(u[3]-u[1],v[3]-v[1]): parent[root(i)]=root(j)
        groups={}
        for i in ids: groups.setdefault(root(i),[]).append(i)
        lines=[]
        for indexes in groups.values():
            indexes.sort(key=lambda i:(words[i][0],words[i][1],i))
            box=[min(words[i][0] for i in indexes),min(words[i][1] for i in indexes),max(words[i][2] for i in indexes),max(words[i][3] for i in indexes)]
            value=' '.join(words[i][4] for i in indexes)
            lines.append((box[1],box[0],min(indexes),box,value))
        lines.sort(key=lambda t:t[:3])
        for idx,(_,__,___,box,value) in enumerate(lines):
            out.append(dict(page=num,column=col,line_index=idx,text=value,bbox=[math.floor(v+.5) for v in box]))
with open('/app/out/lines.jsonl','w') as f:
    for line in out: f.write(json.dumps(line,ensure_ascii=False,separators=(',',':'))+'\n')
PY
