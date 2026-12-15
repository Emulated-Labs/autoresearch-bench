#!/usr/bin/env python3
"""The titanium phosphate glasses: classical melt-quench MD of the three glasses with the
Pedone partial-charge Morse potential (J. Phys. Chem. B 110, 11780) in LAMMPS (CPU, OpenMP), then partial
g(r) -> Faber-Ziman neutron and X-ray S(k) on the output grid, written to --output.
Defaults: --threads 4 --size small --hot-ps 20 --quench-ps 50 --prod-ps 10 --thot 4000 --seed 1 --rcoul 8.0 --kacc 1.0e-4.
Usage: python tip.py /tmp/reference/tip"""
import os, sys, time, argparse, numpy as np
from lammps import lammps
p = argparse.ArgumentParser(); p.add_argument('out', nargs='?', default='/tmp/reference/tip'); p.add_argument('--output', default='/tmp/reference/tip.csv')
p.add_argument('--conditions', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs', 'tip.json')); p.add_argument('--skip-md', action='store_true', help='only rebuild S(k) from existing gofr files'); p.add_argument('--threads', type=int, default=4)
p.add_argument('--hot-ps', type=float, default=20); p.add_argument('--quench-ps', type=float, default=50)
p.add_argument('--prod-ps', type=float, default=10); p.add_argument('--thot', type=float, default=4000)
p.add_argument('--xs', default='0.750,0.741,0.715'); p.add_argument('--seed', type=int, default=1)
p.add_argument('--dt-fs', type=float, default=1.0); p.add_argument('--size', default='small')
p.add_argument('--rcoul', type=float, default=8.0); p.add_argument('--kacc', default='1.0e-4')
A = p.parse_args(); os.makedirs(A.out, exist_ok=True); OUT = os.path.abspath(A.out)
Q = {'Ti': 2.4, 'P': 3.0, 'O': -1.2}; MASS = {'Ti': 47.867, 'P': 30.974, 'O': 15.999}; TY = {'Ti': 1, 'P': 2, 'O': 3}
PED = {('Ti','O'): (0.024235, 2.254703, 2.708943, 1.0), ('P','O'): (0.831326, 2.585833, 1.800790, 1.0),
       ('O','O'): (0.042395, 1.379316, 3.618701, 22.0)}
RHO = {0.750: 0.0765, 0.741: 0.0766, 0.715: 0.0760}
COUNTS = {'large': {0.750: (564, 376), 0.741: (556, 388), 0.715: (540, 430)},
          'small': {0.750: (282, 188), 0.741: (278, 194), 0.715: (270, 214)}}
RC_SR = 7.5
def write_table(fn):
    r = np.linspace(0.6, RC_SR, 3000)
    with open(fn, 'w') as f:
        for (a,b), (D, al, r0, C) in PED.items():
            e = D*((1-np.exp(-al*(r-r0)))**2 - 1) + C/r**12
            fr = -(2*D*al*(1-np.exp(-al*(r-r0)))*np.exp(-al*(r-r0)) - 12*C/r**13)
            e -= e[-1]   # shift to zero at cutoff
            f.write(f'\n{a}{b}\nN {len(r)} R {r[0]} {r[-1]}\n\n')
            for i, (ri, ei, fi) in enumerate(zip(r, e, fr)): f.write(f'{i+1} {ri:.6f} {ei:.10e} {fi:.10e}\n')
def build(x, seed):
    nT, nP = COUNTS[A.size][x]; nO = 2*nT + (5*nP)//2
    els = ['Ti']*nT + ['P']*nP + ['O']*nO; N = len(els); L = (N/RHO[x])**(1/3)
    rng = np.random.default_rng(seed); pos = np.empty((0,3))
    while len(pos) < N:
        t = rng.random(3)*L
        if len(pos):
            d = pos - t; d -= L*np.round(d/L)
            if (np.einsum('ij,ij->i', d, d) < 1.6**2).any(): continue
        pos = np.vstack([pos, t])
    rng.shuffle(els); return els, pos, L
def gofr(frames, els, L, rmax=14.0, dr=0.005):
    els = np.array(els); bins = np.arange(0, rmax+dr, dr); rc = 0.5*(bins[1:]+bins[:-1]); out = {}
    idx = {e: np.where(els==e)[0] for e in ('Ti','P','O')}
    for a in ('Ti','P','O'):
        for b in ('Ti','P','O'):
            if (b,a) in out: out[(a,b)] = out[(b,a)]; continue
            h = np.zeros(len(rc))
            for X in frames:
                Xb = X[idx[b]]
                for ch in np.array_split(idx[a], max(1, len(idx[a])//64)):
                    d = Xb[None,:,:] - X[ch][:,None,:]; d -= L*np.round(d/L); r = np.sqrt((d*d).sum(-1)).ravel()
                    h += np.histogram(r[(r > 1e-6) & (r < rmax)], bins)[0]
            out[(a,b)] = h/(len(frames)*len(idx[a])*4*np.pi*rc**2*dr*(len(idx[b])/L**3))
    return rc, out
log = open(f'{OUT}/md.log', 'a'); T0 = time.time()
def P(*a):
    s = ' '.join(str(v) for v in a); print(s, flush=True); log.write(s+'\n'); log.flush()
P(f'start {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} args {vars(A)}')
write_table(f'{OUT}/pedone.table')
for x in ([] if A.skip_md else [float(v) for v in A.xs.split(',')]):
    t1 = time.time(); els, pos, L = build(x, A.seed)
    with open(f'{OUT}/init_{x:.3f}.data', 'w') as f:
        f.write(f'glass x={x}\n\n{len(els)} atoms\n3 atom types\n\n0 {L} xlo xhi\n0 {L} ylo yhi\n0 {L} zlo zhi\n\nMasses\n\n')
        for e in ('Ti','P','O'): f.write(f'{TY[e]} {MASS[e]}\n')
        f.write('\nAtoms # charge\n\n')
        for i, (e, r) in enumerate(zip(els, pos)): f.write(f'{i+1} {TY[e]} {Q[e]} {r[0]:.5f} {r[1]:.5f} {r[2]:.5f}\n')
    lmp = lammps(cmdargs=['-log', f'{OUT}/lmp_{x:.3f}.log', '-screen', 'none', '-sf', 'omp', '-pk', 'omp', str(A.threads)])
    dt = A.dt_fs/1000; spp = int(round(1/dt))
    nh = int(A.hot_ps*spp); nq = int(A.quench_ps*spp); npr = int(A.prod_ps*spp)
    cmds = f"""
units metal
atom_style charge
boundary p p p
read_data {OUT}/init_{x:.3f}.data
pair_style hybrid/overlay coul/long {A.rcoul} table linear 3000
pair_coeff * * coul/long
pair_coeff 1 3 table {OUT}/pedone.table TiO {RC_SR}
pair_coeff 2 3 table {OUT}/pedone.table PO {RC_SR}
pair_coeff 3 3 table {OUT}/pedone.table OO {RC_SR}
kspace_style pppm {A.kacc}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
timestep {dt}
thermo 1000
min_style cg
minimize 1e-4 1e-4 500 2000
velocity all create {A.thot} {A.seed} mom yes rot yes dist gaussian
fix t all nvt temp {A.thot} {A.thot} 0.1
run {nh}
unfix t
fix t all nvt temp {A.thot} 300 0.1
run {nq}
unfix t
fix t all nvt temp 300 300 0.1
run {2*spp}
dump d all custom {spp//2} {OUT}/prod_{x:.3f}.dump id type xu yu zu
dump_modify d sort id
run {npr}
"""
    for c in cmds.strip().splitlines(): lmp.command(c)
    lmp.close()
    # read dump
    frames = []; lines = open(f'{OUT}/prod_{x:.3f}.dump').read().split('ITEM: TIMESTEP')[1:]
    for blk in lines:
        rows = blk.split('ITEM: ATOMS')[1].strip().splitlines()[1:]
        arr = np.array([r.split() for r in rows], float); frames.append(arr[:, 2:5] % L)
    tys = arr[:,1].astype(int); elsd = [{1:'Ti',2:'P',3:'O'}[t] for t in tys]
    frames_dir = os.path.join(os.path.dirname(os.path.abspath(A.output)), 'frames')  # for ../refinement
    os.makedirs(frames_dir, exist_ok=True)
    np.savez_compressed(f'{frames_dir}/tip{round(x * 1000)}.npz', types=np.array(elsd), frames=np.array(frames), L=L)
    r, g = gofr(frames, elsd, L)
    np.savez_compressed(f'{OUT}/gofr_{x:.3f}.npz', r=r, L=L, N=len(elsd), **{f'{a}-{b}': v for (a,b), v in g.items()})
    def cn(a, b, rcut):
        rho_b = sum(1 for e in elsd if e==b)/L**3; m = r < rcut
        return float(np.trapezoid(4*np.pi*r[m]**2*g[(a,b)][m]*rho_b, r[m]))
    P(f'x={x} N={len(elsd)} L={L:.3f} wall {time.time()-t1:.0f}s n_PO(2.0)={cn("P","O",2.0):.2f} n_TiO(2.6)={cn("Ti","O",2.6):.2f} n_OO(3.0)={cn("O","O",3.0):.2f}')
P(f'TOTAL wall {time.time()-T0:.0f}s end {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}')

# ---- partial g(r) -> Faber-Ziman S(k) on the output grid ----
import json
C = json.load(open(A.conditions)); KOUT = np.round(np.arange(50, 2001)/100.0, 2)
def ff(el, k):
    c = C["xray_form_factor"]["coefficients_a1_b1_a2_b2_a3_b3_a4_b4_c"][el]; s2 = (k/(4*np.pi))**2
    return sum(c[2*i]*np.exp(-c[2*i+1]*s2) for i in range(4)) + c[8]
def sk_total(tag, rad):
    gl = C["glasses"][tag]; rho = gl["number_density_per_A3"]; z = np.load(f'{OUT}/gofr_{gl["x_TiO2"]:.3f}.npz'); r = z['r']
    x = gl["x_TiO2"]; n = np.array([x, 2*(1-x), 2*x + 5*(1-x)]); cc = dict(zip(('Ti','P','O'), n/n.sum()))
    w = {e: (np.full_like(KOUT, C["neutron_coherent_scattering_lengths_fm"][e]) if rad == 'N' else ff(e, KOUT)) for e in cc}
    wm = sum(cc[e]*w[e] for e in cc); taper = 0.5*(1 - np.tanh((r - 12.5)/0.5)); dr = r[1] - r[0]
    s = np.ones_like(KOUT)
    for a in cc:
        for b in cc:
            key = f'{a}-{b}' if f'{a}-{b}' in z.files else f'{b}-{a}'
            sab = 4*np.pi*rho*np.array([np.sum(r**2*(z[key]-1)*taper*np.sinc(k*r/np.pi))*dr for k in KOUT])
            s += cc[a]*cc[b]*w[a]*w[b]/wm**2*sab
    return s
cols = ["k"]; data = [KOUT]
for tag in ("0750", "0741", "0715"):
    for rad in ("N", "X"):
        cols.append(f"S_{rad}_{tag}"); data.append(sk_total(tag, rad))
os.makedirs(os.path.dirname(A.output), exist_ok=True)
with open(A.output, "w", newline="\n") as f:
    f.write(",".join(cols) + "\n")
    for row in np.array(data).T: f.write(f"{row[0]:.2f}," + ",".join(f"{v:.6f}" for v in row[1:]) + "\n")
P(f"wrote {A.output} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
