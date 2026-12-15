"""Instance mAP, preserving overlapping truth/predicted instances and one-to-one matches.

    python3 -m metric PRED.tif TRUTH.tif    scores one label image against another
"""
import json,sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from cellabel.geometry import rasterize
THRESHOLDS=tuple(.5+i/20 for i in range(10))

def from_labels(labels):
    return [np.flatnonzero(labels.ravel()==i) for i in np.unique(labels) if i>0]

def from_app(app):
    result=[]
    for regions in app.cells.values():
        mask=np.zeros((app.H,app.W),bool)
        for region in regions:mask |= rasterize(region,(app.H,app.W))
        if mask.any():result.append(np.flatnonzero(mask.ravel()))
    return result

def decode_rle(text,width,height):
    pairs=np.asarray([int(x) for x in text.split()],dtype=np.int64)
    if len(pairs)%2:raise ValueError('odd RLE length')
    pieces=[]
    for start,length in pairs.reshape(-1,2):
        if start<1 or length<1 or start-1+length>width*height:raise ValueError('RLE outside image')
        col=np.arange(start-1,start-1+length);pieces.append((col%height)*width+col//height)
    return np.unique(np.concatenate(pieces)) if pieces else np.array([],dtype=np.int64)

def score_instances(pred,truth):
    iou=np.zeros((len(pred),len(truth)),float)
    for i,p in enumerate(pred):
        for j,t in enumerate(truth):
            inter=np.intersect1d(p,t,assume_unique=True).size
            union=len(p)+len(t)-inter
            iou[i,j]=inter/union if union else 0
    rows=[]
    for th in THRESHOLDS:
        tp=int(np.sum(maximum_bipartite_matching(csr_matrix(iou>th),perm_type='column')>=0)) if iou.size else 0
        fp,fn=len(pred)-tp,len(truth)-tp
        rows.append({'iou':round(th,2),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp+fn) if tp+fp+fn else 1.})
    return {'map':float(np.mean([r['precision'] for r in rows])),
            'mean_iou':float(iou.max(axis=0).mean()) if iou.size else (0. if truth else 1.),
            'n_pred':len(pred),'n_truth':len(truth),'thresholds':rows,
            'recall_50':rows[0]['tp']/len(truth) if truth else 1.}

def score_labels(pred,truth):
    if pred.shape!=truth.shape or pred.ndim!=2:raise ValueError('different label shapes')
    return score_instances(from_labels(pred),from_labels(truth))

def aggregate(episodes):
    groups=sorted({e['stratum'] for e in episodes})
    if not groups:raise ValueError('empty evaluation')
    means={g:float(np.mean([e['map'] for e in episodes if e['stratum']==g])) for g in groups}
    return {'score':float(np.mean(list(means.values()))),'stratum_scores':means}

if __name__=='__main__':
    import tifffile
    if len(sys.argv)!=3: raise SystemExit('usage: python3 -m metric PRED.tif TRUTH.tif')
    print(json.dumps(score_labels(tifffile.imread(sys.argv[1]),tifffile.imread(sys.argv[2])),indent=2))
