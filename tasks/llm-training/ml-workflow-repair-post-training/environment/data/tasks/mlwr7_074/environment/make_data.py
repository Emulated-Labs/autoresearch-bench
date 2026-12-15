import sys, json, csv, os, math
sys.path.insert(0, '/opt')
import torch
from scheduler.cosine_lr import CosineLRScheduler
args=dict(t_initial=30,lr_min=0.00012,warmup_t=5,warmup_lr_init=0.001,noise_range_t=[2,24],noise_pct=0.21,noise_std=0.4,noise_seed=1937)
base=0.073
os.makedirs('/data/runs',exist_ok=True)
with open('/data/sched_args.json','w') as f: json.dump(dict(base_lr=base,**args),f,indent=2)
def rates(seed=None):
    p=torch.nn.Parameter(torch.tensor(0.0)); opt=torch.optim.SGD([p],lr=base)
    a=dict(args)
    if seed is not None: a['noise_seed']=seed
    s=CosineLRScheduler(opt,**a)
    arr=[]
    for e in range(30):
        s.step(e); arr.append(opt.param_groups[0]['lr'])
    return arr
expected=rates(); wrong=rates(1938)
runs=[('cedar',11,'shift'),('larch',18,'seed'),('maple',30,'clean'),('spruce',4,'shift')]
def value(e,cut,mode): return expected[e] if e<cut or mode=='clean' else (expected[e-1] if mode=='shift' else wrong[e])
for name,cut,mode in runs:
    os.makedirs('/data/runs/'+name)
    with open('/data/runs/'+name+'/summary.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','lr','train_loss','eval_loss'])
        for e in range(30): w.writerow([e,format(value(e,cut,mode),'.9e'),format(2.1/(1+e*.09)+.01*math.sin(e),'.8f'),format(2.2/(1+e*.075),'.8f')])
with open('/tmp/expected.json','w') as f:
    json.dump({'expected':[format(x,'.10e') for x in expected], 'first_bad_epoch':{name:next((e for e in range(30) if abs(value(e,cut,mode)-expected[e])>1e-9*abs(expected[e])),None) for name,cut,mode in runs}}, f)
