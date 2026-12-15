#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import glob, json, os
import nibabel as nib
import numpy as np
scores=[]
for name in sorted(glob.glob('/app/gt/*.nii.gz')):
    case=os.path.basename(name)[:-7]
    a=np.asarray(nib.load(name).dataobj)
    b=np.asarray(nib.load('/app/pred/'+case+'.nii.gz').dataobj).copy()
    path='/app/pred/'+case+'.json'
    if os.path.exists(path):
        with open(path) as f: mapping=json.load(f)['label_map']
        orig=b.copy()
        for src,dst in mapping.items(): b[orig==int(src)]=dst
    d=[]
    for label in (1,2):
        if a.shape != b.shape: d.append(0.0); continue
        x=a==label; y=b==label
        n=int(x.sum())+int(y.sum())
        d.append(2*int((x&y).sum())/n if n else 1.0)
    scores.append((case,d))
result={k:format(sum(d[i] for _,d in scores)/len(scores),'.6f') for i,k in enumerate(('anterior','posterior'))}
result['worst']=[case for case,d in sorted(scores,key=lambda row: ((row[1][0]+row[1][1])/2,row[0]))[:3]]
with open('/app/out/dice.json','w') as f: json.dump(result,f)
PY
