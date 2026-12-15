#!/bin/bash
set -eu
mkdir -p /app/out
python3 - /app /app/out/anomaly_eval.json <<'PYTHON'
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label

root=Path(sys.argv[1]); result={}
for folder in sorted((root/'maps').iterdir()):
    if not folder.is_dir(): continue
    values=[]; weights=[]; normal=[]; images=[]; labels=[]; regions=0
    for mp in sorted(folder.glob('*.npy')):
        arr=np.load(mp, allow_pickle=False)
        mask=np.asarray(Image.open(root/'masks'/f'{mp.stem}.png')) != 0
        arr=arr[np.arange(128)*arr.shape[0]//128][:,np.arange(128)*arr.shape[1]//128]
        comp, count = label(mask, structure=np.ones((3,3)))
        sizes=np.bincount(comp.ravel())
        w=np.zeros(mask.shape, np.float64)
        if count: w[mask]=1.0/sizes[comp[mask]]
        values.append(arr.ravel()); weights.append(w.ravel()); normal.append((~mask).ravel())
        images.append(arr.max()); labels.append(mask.any()); regions += count
    v=np.concatenate(values); w=np.concatenate(weights); n=np.concatenate(normal)
    order=np.argsort(-v, kind='stable'); v=v[order]; w=w[order]; n=n[order]
    ends=np.r_[np.flatnonzero(v[:-1] != v[1:]), len(v)-1]
    x=np.r_[0, np.cumsum(n, dtype=np.int64)[ends]/n.sum()]
    y=np.r_[0, np.cumsum(w, dtype=np.float64)[ends]/regions]
    k=np.searchsorted(x,.3,side='left')
    area=np.sum((x[1:k]-x[:k-1])*(y[1:k]+y[:k-1])*.5)
    yc=y[k-1]+(y[k]-y[k-1])*(.3-x[k-1])/(x[k]-x[k-1])
    area+=(.3-x[k-1])*(yc+y[k-1])*.5
    im=np.array(images); lab=np.array(labels); diff=im[lab,None]-im[None,~lab]
    auc=((diff>0).sum()+.5*(diff==0).sum())/diff.size
    result[folder.name]={'pro_auc_0.3':f'{area/.3:.6f}','image_auroc':f'{auc:.6f}'}
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
PYTHON
