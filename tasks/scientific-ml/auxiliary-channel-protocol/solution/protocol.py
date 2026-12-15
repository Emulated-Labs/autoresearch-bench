import numpy as np, torch
def probe(n, rng):
    low=torch.from_numpy(rng.standard_normal((n,1,12,12)).astype(np.float32))
    up=torch.nn.functional.interpolate(low,size=(28,28),mode="bilinear",align_corners=False).reshape(n,784).numpy()
    return ((up-up.mean())/(up.std()+1e-6)).astype(np.float32)

PARAMS = {'probe_n': 40000, 'distill_epochs': 200, 'distill_lr': 0.0005, 'distill_bs': 512}
