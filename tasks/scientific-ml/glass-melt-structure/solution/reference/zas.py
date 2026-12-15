#!/usr/bin/env python3
"""The zinc aluminosilicate glasses: classical melt-quench molecular dynamics of each glass with the Pedone
partial-charge pair potential (J. Phys. Chem. B 110, 11780) (Morse + r^-12 + Coulomb, no fitting), in LAMMPS
(pair_style pedone + coul/long, PPPM), then partial pair distribution functions and their Faber-Ziman weighted
transforms with the scattering lengths and form factors of inputs/zas.json.

Protocol per glass: 1,000 atoms at the measured number density; NVT 15 ps at 3500 K, 30 ps linear quench to 300 K,
5 ps at 300 K, 10 ps sampling (50 frames); dt 1 fs. The 16 glasses run as 4 single-thread processes on 4 cores.

usage: python zas.py [OUTPUT_CSV] [WORKDIR]
"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np

COND = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs', 'zas.json')
EL = ['Zn', 'Al', 'Si', 'O']
Q = {'Zn': 1.2, 'Al': 1.8, 'Si': 2.4, 'O': -1.2}
MASS = {'Zn': 65.38, 'Al': 26.982, 'Si': 28.086, 'O': 15.999}
PED = {('Si', 'O'): (0.340554, 2.006700, 2.100000, 1.0),
       ('Al', 'O'): (0.361581, 1.900442, 2.164818, 0.9),
       ('Zn', 'O'): (0.001221, 3.150679, 2.851850, 1.0),
       ('O', 'O'): (0.042395, 1.379316, 3.618701, 22.0)}
PROTO = dict(melt=15, quench=30, anneal=5, prod=10, Tmelt=3500, nfr=50)
PAIRS = [(a, b) for i, a in enumerate(EL) for b in EL[i:]]
GRID = np.round(np.arange(50, 2001) / 100.0, 2)


def counts(mf, natoms):
    x, y, s = mf['ZnO'], mf['Al2O3'], mf['SiO2']
    tot = 2 * x + 5 * y + 3 * s
    sc = natoms / tot
    n = {'ZnO': int(round(x * sc)), 'Al2O3': int(round(y * sc)), 'SiO2': int(round(s * sc))}
    return {'Zn': n['ZnO'], 'Al': 2 * n['Al2O3'], 'Si': n['SiO2'], 'O': n['ZnO'] + 3 * n['Al2O3'] + 2 * n['SiO2']}


def build(N, rho, seed):
    ntot = sum(N.values()); L = (ntot / rho) ** (1 / 3)
    rng = np.random.default_rng(seed)
    types = sum([[e] * N[e] for e in EL], []); rng.shuffle(types)
    pos = []
    for t in types:
        for _ in range(20000):
            p = rng.uniform(0, L, 3)
            if not pos:
                break
            d = np.array(pos) - p; d -= L * np.round(d / L)
            if np.min(np.einsum('ij,ij->i', d, d)) > 1.6 ** 2:
                break
        pos.append(p)
    return types, np.array(pos), L


def md(glass, workdir, natoms=1000, seed=1):
    import lammps
    N = counts(glass['mole_fraction'], natoms)
    types, pos, L = build(N, glass['number_density_per_A3'], seed)
    data = os.path.join(workdir, glass['id'] + '.data')
    with open(data, 'w') as f:
        f.write('glass\n\n%d atoms\n%d atom types\n\n' % (len(types), len(EL)))
        f.write('0 %.6f xlo xhi\n0 %.6f ylo yhi\n0 %.6f zlo zhi\n\nMasses\n\n' % (L, L, L))
        for i, e in enumerate(EL):
            f.write('%d %.4f\n' % (i + 1, MASS[e]))
        f.write('\nAtoms # charge\n\n')
        for i, (t, p) in enumerate(zip(types, pos)):
            f.write('%d %d %.3f %.6f %.6f %.6f\n' % (i + 1, EL.index(t) + 1, Q[t], *p))
    lmp = lammps.lammps(cmdargs=['-log', os.path.join(workdir, glass['id'] + '.log'), '-screen', 'none',
                                 '-sf', 'omp', '-pk', 'omp', '1'])
    dt = 0.001
    P = PROTO
    cmds = ['units metal', 'atom_style charge', 'boundary p p p', f'read_data {data}',
            'pair_style hybrid/overlay pedone 5.5 coul/long 10.0', 'kspace_style pppm 1.0e-4']
    for (a, b), (D, A, R0, C) in PED.items():
        i, j = sorted((EL.index(a) + 1, EL.index(b) + 1))
        cmds.append(f'pair_coeff {i} {j} pedone {D} {A} {R0} {C}')
    cmds += ['pair_coeff * * coul/long', 'neighbor 1.0 bin', 'neigh_modify every 1 delay 0 check yes',
             f'timestep {dt}', 'thermo 1000', 'min_style cg', 'minimize 1e-6 1e-8 500 5000',
             f'velocity all create {P["Tmelt"]} {seed} mom yes rot no dist gaussian',
             f'fix nvt all nvt temp {P["Tmelt"]} {P["Tmelt"]} 0.1', f'run {int(P["melt"] / dt)}', 'unfix nvt',
             f'fix nvt all nvt temp {P["Tmelt"]} 300 0.1', f'run {int(P["quench"] / dt)}', 'unfix nvt',
             'fix nvt all nvt temp 300 300 0.1', f'run {int(P["anneal"] / dt)}']
    for c in cmds:
        lmp.command(c)
    frames = []
    for _ in range(P['nfr']):
        lmp.command(f'run {int(P["prod"] / dt / P["nfr"])}')
        x = np.ctypeslib.as_array(lmp.gather_atoms('x', 1, 3)).reshape(-1, 3).copy()
        frames.append(np.mod(x, L))
    lmp.close()
    return types, frames, L


def partial_g(types, frames, L, dr=0.01):
    idx = {e: np.array([i for i, t in enumerate(types) if t == e]) for e in EL}
    rmax = L / 2; edges = np.arange(0, rmax + dr, dr)
    H = {p: np.zeros(len(edges) - 1) for p in PAIRS}
    for X in frames:
        for (a, b) in PAIRS:
            A, B = X[idx[a]], X[idx[b]]
            for i0 in range(0, len(A), 256):
                d = A[i0:i0 + 256, None, :] - B[None, :, :]; d -= L * np.round(d / L)
                r = np.sqrt(np.einsum('ijk,ijk->ij', d, d)).ravel()
                H[(a, b)] += np.histogram(r[(r > 1e-6) & (r < rmax)], edges)[0]
    rc = 0.5 * (edges[1:] + edges[:-1]); shell = 4 * np.pi * rc ** 2 * dr
    return rc, {p: H[p] / (len(frames) * len(idx[p[0]]) * len(idx[p[1]]) / L ** 3 * shell) for p in PAIRS}


def form_factor(cf, k):
    s = k / (4 * np.pi)
    return cf['c'] + sum(a * np.exp(-b * s * s) for a, b in zip(cf['a'], cf['b']))


def totals(glass, cond, rc, g, k):
    c = glass['atom_fraction']; rho = glass['number_density_per_A3']
    win = np.sinc(rc / rc[-1]); dr = rc[1] - rc[0]
    j0 = np.sin(np.outer(k, rc)) / np.outer(k, rc)
    Sp = {p: 1 + 4 * np.pi * rho * (j0 * (rc ** 2 * (g[p] - 1) * win)[None, :]).sum(1) * dr for p in PAIRS}
    out = []
    for rad in 'NX':
        if rad == 'N':
            w = {e: np.full_like(k, cond['neutron_coherent_scattering_length_fm'][e]) for e in EL}
        else:
            w = {e: form_factor(cond['xray_form_factor']['coefficients'][e], k) for e in EL}
        wm = sum(c[e] * w[e] for e in EL)
        tot = sum((1 if a == b else 2) * c[a] * c[b] * w[a] * w[b] * (Sp[(a, b)] - 1) for a, b in PAIRS)
        out.append(1 + tot / wm ** 2)
    return out


def one(args):
    glass, cond, workdir = args
    t0 = time.time()
    types, frames, L = md(glass, workdir)
    frames_dir = os.path.join(os.path.dirname(os.path.abspath(workdir)), 'frames')  # for ../refinement
    os.makedirs(frames_dir, exist_ok=True)
    np.savez_compressed(os.path.join(frames_dir, 'zas' + glass['id'][1:] + '.npz'), types=np.array(types),
                        frames=np.array(frames), L=L)
    rc, g = partial_g(types, frames, L)
    SN, SX = totals(glass, cond, rc, g, GRID)
    print(f'{glass["id"]} done in {time.time() - t0:.0f} s', flush=True)
    return glass['id'], SN, SX


def main(out='/tmp/reference/zas.csv', workdir='/tmp/reference/zas'):
    os.environ['OMP_NUM_THREADS'] = '1'
    cond = json.load(open(COND))
    os.makedirs(workdir, exist_ok=True)
    with mp.get_context('spawn').Pool(4) as pool:
        res = dict((gid, (sn, sx)) for gid, sn, sx in pool.map(one, [(g, cond, workdir) for g in cond['glasses']], chunksize=1))
    cols = ['k'] + [f"{g['id']}_{rad}" for g in cond['glasses'] for rad in 'NX']
    with open(out, 'w') as f:
        f.write(','.join(cols) + '\n')
        for i, k in enumerate(GRID):
            vals = []
            for col in cols[1:]:
                gid, rad = col.split('_')
                vals.append(res[gid][0 if rad == 'N' else 1][i])
            f.write(f'{k:.2f},' + ','.join(f'{v:.6f}' for v in vals) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
