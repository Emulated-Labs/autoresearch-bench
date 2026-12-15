import os, json, contextlib
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

def worker(rank, world, steps, dest, port):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(48, 48), torch.nn.ReLU(), torch.nn.Linear(48, 48), torch.nn.ReLU(), torch.nn.Linear(48, 16))
    ddp = DDP(model, bucket_cap_mb=0.01)
    names = {id(p): n for n,p in ddp.named_parameters()}
    hooks, micros, buckets = [], [], {}
    state = {'seq': 0}
    def hook(s, bucket):
        b = bucket.index()
        hooks.append(dict(rank=rank, call=len(hooks), backward=s['seq'], bucket=b, elements=bucket.buffer().numel(), dtype=str(bucket.buffer().dtype)))
        buckets[str(b)] = [dict(name=names[id(p)], elements=p.numel()) for p in bucket.parameters()]
        return allreduce_hook(dist.group.WORLD, bucket)
    ddp.register_comm_hook(state, hook)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.0001)
    for step in range(steps):
        opt.zero_grad()
        for micro in range(4):
            seq=step*4+micro
            actual = micro != 3 if step not in (3, 7, 11, 15, 20) else micro != 0
            if step in (5, 13): actual = micro in (1, 3)
            intended = actual if seq not in (15, 29, 45, 55, 60) else not actual
            micros.append(dict(opt_step=step, micro=micro, backward=seq, no_sync=intended))
            state['seq']=seq
            with ddp.no_sync() if actual else contextlib.nullcontext():
                ddp(torch.ones(2,48)*(rank+1)).sum().backward()
        opt.step()
    os.makedirs(dest, exist_ok=True)
    # Capture only the prefix through the interrupted step on the affected rank.
    if steps > 10 and rank == 2:
        hooks = [h for h in hooks if h['backward'] < 19*4+2]
    for label, rows in [('hook', hooks), ('microsteps', micros)]:
        with open(f'{dest}/{label}_rank{rank}.jsonl','w') as f:
            for row in rows: f.write(json.dumps(row, sort_keys=True)+'\n')
    if rank == 0:
        # Bucket layout is stable after reducer rebuilding; records include sizes.
        with open(f'{dest}/buckets.json','w') as f: json.dump(buckets,f,sort_keys=True)
    dist.destroy_process_group()

if __name__ == '__main__':
    mp.spawn(worker, args=(4,24,'/generated/run',29751), nprocs=4, join=True)
    mp.spawn(worker, args=(2,6,'/generated/practice',29752), nprocs=2, join=True)
    with open('/generated/run/crash.json','w') as f: json.dump({'opt_step':19},f)
    with open('/generated/practice/crash.json','w') as f: json.dump({'opt_step':6},f)
