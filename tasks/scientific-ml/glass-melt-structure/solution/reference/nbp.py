#!/usr/bin/env python3
"""The sodium niobium phosphate glasses. Per glass: (A) classical Pedone-form melt-quench in OpenMM (Morse + r^-12 + partial charges O -1.2, Na 0.6, P 3.0, Nb 3.0; the
Nb-O Morse r0 fitted so cubic NaNbO3 relaxes to a = 3.93 A), 600 atoms at the stated density, 50 ps at 3000 K, 270 ps quench,
20 ps at 300 K; (B) MACE-MP-0 small MD on the GPU: 2 ps at 1200 K, 4 ps cooling, 1 ps and 2 ps sampling at 300 K; partial g(r)
-> Faber-Ziman S(k).
Usage: python nbp.py [--out /tmp/reference/nbp.csv]"""
import argparse, json, os, time, numpy as np
import openmm as mm, openmm.unit as u
import torch
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers
from ase.md.langevin import Langevin
from mace.calculators import mace_mp
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/tmp/reference/nbp.csv')
ap.add_argument('--conditions', default=__file__.rsplit('/', 1)[0] + '/inputs/nbp.json'); ap.add_argument('--model', default='/opt/models/mace-mp-0-small.model')
ap.add_argument('--natoms', type=int, default=600); args = ap.parse_args()
torch.set_num_threads(2)
C = json.load(open(args.conditions)); EL = ['Nb', 'Na', 'P', 'O']; PAIRS = [(a, b) for i, a in enumerate(EL) for b in EL[i:]]
EV = 96.48533212; CHG = {'O': -1.2, 'Na': 0.6, 'P': 3.0, 'Nb': 3.0}
FF = {frozenset(('O', 'O')): (0.042395, 1.379316, 3.618701, 22.0), frozenset(('Na', 'O')): (0.023363, 1.763867, 3.006315, 5.0),
      frozenset(('P', 'O')): (0.831326, 2.585833, 1.800790, 1.0)}
PLAT = next(p for p in ['CUDA', 'OpenCL', 'CPU'] if p in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())])
def system(symbols, L, ff, cutoff=0.9):
    types = sorted(set(symbols)); ti = {t: i for i, t in enumerate(types)}; n = len(types); S = mm.System(); Ln = L / 10
    S.setDefaultPeriodicBoxVectors(mm.Vec3(Ln, 0, 0), mm.Vec3(0, Ln, 0), mm.Vec3(0, 0, Ln))
    for s in symbols: S.addParticle(atomic_masses[atomic_numbers[s]])
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(cutoff); nb.setEwaldErrorTolerance(5e-4)
    for s in symbols: nb.addParticle(CHG[s], 0.1, 0.0)
    S.addForce(nb); tab = {k: np.zeros(n * n) for k in 'DArC'}
    for i, a in enumerate(types):
        for j, b in enumerate(types):
            p = ff.get(frozenset((a, b)))
            if p is None: continue
            for k, v in zip('DArC', (p[0] * EV, p[1] * 10, p[2] / 10, p[3] * EV * 1e-12)): tab[k][i * n + j] = v
    cf = mm.CustomNonbondedForce('D*((1-exp(-A*(r-r0)))^2-1) + C/r^12; D=Dt(t1,t2); A=At(t1,t2); r0=rt(t1,t2); C=Ct(t1,t2)')
    for k, nm in zip('DArC', ('Dt', 'At', 'rt', 'Ct')): cf.addTabulatedFunction(nm, mm.Discrete2DFunction(n, n, list(tab[k])))
    cf.addPerParticleParameter('t'); cf.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cf.setCutoffDistance(cutoff)
    for s in symbols: cf.addParticle([ti[s]])
    S.addForce(cf); return S
def context(S, integ):
    props = {'Precision': 'mixed'} if PLAT in ('CUDA', 'OpenCL') else {'Threads': '2'}
    return mm.Context(S, integ, mm.Platform.getPlatformByName(PLAT), props)
def fit_r0(target=3.93, n=5):
    frac = {'Na': [(0, 0, 0)], 'Nb': [(.5, .5, .5)], 'O': [(.5, .5, 0), (.5, 0, .5), (0, .5, .5)]}; syms, fp = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for e, lst in frac.items():
                    for f in lst: syms.append(e); fp.append((np.array(f) + (i, j, k)) / n)
    fp = np.array(fp)
    def energy(a, r0):
        ff = dict(FF); ff[frozenset(('Nb', 'O'))] = (0.2, 2.2, r0, 1.0); S = system(syms, a * n, ff)
        ctx = context(S, mm.VerletIntegrator(0.001)); ctx.setPositions(fp * a * n / 10)
        return ctx.getState(getEnergy=True).getPotentialEnergy()._value
    def a_eq(r0):
        g = np.arange(3.70, 4.30, 0.02); E = [energy(x, r0) for x in g]; i = int(np.argmin(E)); p = np.polyfit(g[max(i - 3, 0):i + 4], E[max(i - 3, 0):i + 4], 2)
        return -p[1] / (2 * p[0])
    lo, hi = 1.6, 2.6
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if a_eq(mid) < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)
def counts(g, nat):
    xf = g['analysed_mole_fractions']; per = np.array([xf['Nb2O5'] * 2, xf['Na2O'] * 2, xf['P2O5'] * 2, xf['Nb2O5'] * 5 + xf['Na2O'] + xf['P2O5'] * 5])
    nb, na, p = [int(round(v * nat / per.sum())) for v in per[:3]]; return {'Nb': nb, 'Na': na, 'P': p, 'O': int(round((5 * nb + na + 5 * p) / 2))}
def random_box(cnt, dens, seed=7, dmin=1.7):
    rng = np.random.default_rng(seed); mass = sum(atomic_masses[atomic_numbers[e]] * n for e, n in cnt.items()) / 6.02214076e23
    L = (mass / dens * 1e24) ** (1 / 3); syms = [e for e, n in cnt.items() for _ in range(n)]; rng.shuffle(syms); pos = []
    for s in syms:
        for _ in range(20000):
            p = rng.random(3) * L
            if not pos: break
            d = np.array(pos) - p; d -= L * np.round(d / L)
            if np.min(np.linalg.norm(d, axis=1)) > dmin: break
        pos.append(p)
    return syms, np.array(pos), L
def fx(el, k):
    a = C['xray_form_factor']['coefficients_a1_b1_a2_b2_a3_b3_a4_b4_c'][el]; s2 = (k / (4 * np.pi)) ** 2
    return sum(a[2 * i] * np.exp(-a[2 * i + 1] * s2) for i in range(4)) + a[8]
def totals(g, syms, L, frames, k):
    c = g['atomic_fractions']; rho = g['number_density_per_A3']; syms = np.array(syms); rmax = L / 2; dr = 0.01
    edges = np.arange(0, rmax + 1e-9, dr); rc = 0.5 * (edges[1:] + edges[:-1]); idx = {e: np.where(syms == e)[0] for e in EL}; Sab = {}
    win = np.sinc(rc / rmax); ker = np.sinc(np.outer(k, rc) / np.pi) * (rc ** 2 * win * dr)[None, :]
    for (a, b) in PAIRS:
        h = np.zeros(len(rc))
        for f in frames[::2]:
            d = f[idx[a]][:, None, :] - f[idx[b]][None, :, :]; d -= L * np.round(d / L); r = np.linalg.norm(d, axis=2)
            if a == b: r = r[np.triu_indices(len(idx[a]), 1)]
            h += np.histogram(r.ravel(), edges)[0]
        na, nb_ = len(idx[a]), len(idx[b]); npair = na * (na - 1) / 2 if a == b else na * nb_
        gab = h / len(frames[::2]) / (npair / L ** 3 * 4 * np.pi * rc ** 2 * dr)
        Sab[(a, b)] = 1 + 4 * np.pi * rho * ker @ (gab - 1)
    out = {}
    for rad in 'NX':
        w = {e: (np.full_like(k, C['neutron_coherent_scattering_lengths_fm'][e]) if rad == 'N' else fx(e, k)) for e in EL}
        avg = sum(c[e] * w[e] for e in EL)
        out[rad] = 1 + sum((2 - (a == b)) * c[a] * c[b] * w[a] * w[b] / avg ** 2 * (Sab[(a, b)] - 1) for (a, b) in PAIRS)
    return out
t0 = time.time(); r0 = fit_r0(); print(f'platform {PLAT}; Nb-O r0 {r0:.4f} A ({time.time() - t0:.0f} s)', flush=True)
calc = mace_mp(model=args.model, default_dtype='float32', device='cuda' if torch.cuda.is_available() else 'cpu')
grid = np.round(np.arange(50, 2351) / 100.0, 2); cols, data = ['k'], [grid]
for lab, g in C['glasses'].items():
    ts = time.time(); syms, pos, L = random_box(counts(g, args.natoms), g['mass_density_g_cm3'])
    ff = dict(FF); ff[frozenset(('Nb', 'O'))] = (0.2, 2.2, r0, 1.0); S = system(syms, L, ff)
    integ = mm.LangevinMiddleIntegrator(3000 * u.kelvin, 5 / u.picosecond, 1 * u.femtoseconds); integ.setRandomNumberSeed(11)
    ctx = context(S, integ); ctx.setPositions(pos / 10); mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 1000)
    ctx.setVelocitiesToTemperature(3000 * u.kelvin, 3); integ.step(50000)
    for i in range(100): integ.setTemperature((3000 - 27 * (i + 1)) * u.kelvin); integ.step(2700)
    integ.setTemperature(300 * u.kelvin); integ.step(20000)
    pos = ctx.getState(getPositions=True, enforcePeriodicBox=True).getPositions(asNumpy=True)._value * 10; del ctx, integ
    b = Atoms(syms, positions=pos, cell=[L] * 3, pbc=True); b.calc = calc
    dyn = Langevin(b, 2 * units.fs, temperature_K=1200, friction=0.01 / units.fs, rng=np.random.default_rng(5)); dyn.run(1000)
    for i in range(10): dyn.set_temperature(temperature_K=1200 - 90 * (i + 1)); dyn.run(200)
    dyn.set_temperature(temperature_K=300); dyn.run(500); frames = []
    for i in range(100): dyn.run(10); frames.append(b.get_positions(wrap=True).copy())
    frames_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), 'frames')  # for ../refinement
    os.makedirs(frames_dir, exist_ok=True)
    np.savez_compressed(os.path.join(frames_dir, 'nbp' + {'x0.025': '025', 'x0.10': '100', 'x0.20': '200', 'x0.40': '400'}[lab] + '.npz'),
                        types=np.array(syms), frames=np.array(frames), L=L)
    tot = totals(g, syms, L, np.array(frames), grid)
    for rad in 'NX': cols.append(f'{rad}_{lab}'); data.append(tot[rad])
    print(f'{lab}: {time.time() - ts:.0f} s', flush=True)
with open(args.out, 'w') as f:
    f.write(','.join(cols) + '\n')
    for row in np.column_stack(data): f.write(','.join(f'{row[0]:.2f}' if i == 0 else f'{v:.6f}' for i, v in enumerate(row)) + '\n')
print(f'wrote {args.out} ({time.time() - t0:.0f} s)')
