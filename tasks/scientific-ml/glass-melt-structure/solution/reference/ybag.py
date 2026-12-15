#!/usr/bin/env python3
"""The Yb3Al5O12 melt: MACE-MP-0 medium molecular dynamics of the melt, then partial
pair distribution functions, Faber-Ziman partial structure factors and the four weighted totals.

Protocol: 25 formula units (500 atoms) placed at random in a cubic box at the stated density, short FIRE relaxation, Langevin
NVT with 2 fs steps: 4 ps at 4000 K, 4 ps at 2250 K, then 8 ps sampled every 20 fs. Lu stands in for Yb in the dynamics
(MACE-MP-0's training data treat Yb with a divalent pseudopotential, which suits Yb3+ oxides poorly; Lu3+ is its neighbour,
0.01 A smaller); the scattering weights are Yb's.
Usage: python ybag.py [--cation Lu|Yb] [--nfu 25] [--out /tmp/reference/ybag.csv]"""
import argparse, json, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cation", default="Lu")
ap.add_argument("--nfu", type=int, default=25)
ap.add_argument("--melt_ps", type=float, default=4.0)
ap.add_argument("--eq_ps", type=float, default=4.0)
ap.add_argument("--prod_ps", type=float, default=8.0)
ap.add_argument("--model", default="/opt/models/mace-mp-0-medium.model")
ap.add_argument("--conditions", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs", "ybag.json"))
ap.add_argument("--out", default="/tmp/reference/ybag.csv")
ap.add_argument("--seed", type=int, default=1639)
a = ap.parse_args()
t0 = time.time()
import torch
torch.set_num_threads(4)
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE
from mace.calculators import mace_mp

cond = json.load(open(a.conditions))
T = float(cond["temperature_K"]); dens = float(cond["mass_density_g_cm3"])
M = 3 * 173.045 + 5 * 26.9815 + 12 * 15.999
L = (a.nfu * M / 6.02214e23 / dens * 1e24) ** (1 / 3)
rng = np.random.default_rng(a.seed)
syms = [a.cation] * (3 * a.nfu) + ["Al"] * (5 * a.nfu) + ["O"] * (12 * a.nfu)
pos = []
for _ in syms:
    for _try in range(100000):
        p = rng.random(3) * L
        if not pos:
            pos.append(p); break
        d = np.array(pos) - p; d -= L * np.round(d / L)
        if np.min(np.linalg.norm(d, axis=1)) > 1.6:
            pos.append(p); break
    else:
        raise SystemExit("could not place atoms")
at = Atoms(syms, positions=np.array(pos), cell=[L, L, L], pbc=True)
at.calc = mace_mp(model=a.model, device="cuda" if torch.cuda.is_available() else "cpu", default_dtype="float32")
FIRE(at, logfile=None).run(fmax=2.0, steps=200)
MaxwellBoltzmannDistribution(at, temperature_K=4000, rng=rng)
dt = 2.0 * units.fs


def run(temp, ps, every=None, frames=None):
    dyn = Langevin(at, dt, temperature_K=temp, friction=0.02 / units.fs, rng=rng)
    for i in range(int(round(ps * 500))):
        dyn.run(1)
        if every and i % every == 0:
            frames.append(at.get_positions(wrap=True).copy())


run(4000, a.melt_ps)
run(T, a.eq_ps)
frames = []
run(T, a.prod_ps, every=10, frames=frames)
sym = np.array(at.get_chemical_symbols()); sym[sym == a.cation] = "Yb"
frames_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "frames")  # for ../refinement
os.makedirs(frames_dir, exist_ok=True)
np.savez_compressed(os.path.join(frames_dir, "ybag.npz"), types=sym, frames=np.array(frames), L=L)
V = at.get_volume(); rho = len(at) / V
c = {"Al": 0.25, "Yb": 0.15, "O": 0.60}
pairs = [("Al", "Al"), ("Al", "Yb"), ("Al", "O"), ("Yb", "Yb"), ("Yb", "O"), ("O", "O")]
dr = 0.01; rmax = L / 2; r = np.arange(dr / 2, rmax, dr)
g = {}
for (p1, p2) in pairs:
    ia = np.where(sym == p1)[0]; ib = np.where(sym == p2)[0]
    hist = np.zeros(len(r))
    for P in frames:
        d = P[ib][None, :, :] - P[ia][:, None, :]; d -= L * np.round(d / L)
        dd = np.linalg.norm(d, axis=-1).ravel(); dd = dd[(dd > 1e-6) & (dd < rmax)]
        h, _ = np.histogram(dd, bins=len(r), range=(0, len(r) * dr)); hist += h
    g[(p1, p2)] = hist / (len(frames) * len(ia) * (len(ib) / V) * 4 * np.pi * r ** 2 * dr)
Q = np.round(np.arange(50, 2001) / 100.0, 2)
win = np.sinc(r / rmax)
kern = np.sinc(np.outer(Q, r) / np.pi) * (r ** 2 * win * dr)[None, :]
S = {pr: 1 + 4 * np.pi * rho * (kern @ (g[pr] - 1)) for pr in pairs}
bl = cond["neutron_coherent_scattering_lengths_fm"]
cm = cond["xray_form_factor"]["coefficients_a1_b1_a2_b2_a3_b3_a4_b4_c"]


def fx(el):
    k = cm[el]; s2 = (Q / (4 * np.pi)) ** 2
    return sum(k[2 * i] * np.exp(-k[2 * i + 1] * s2) for i in range(4)) + k[8]


def total(w):
    num = sum((2 - (p1 == p2)) * c[p1] * c[p2] * w[p1] * w[p2] * (S[(p1, p2)] - 1) for (p1, p2) in pairs)
    return 1 + num / sum(c[e] * w[e] for e in c) ** 2


out = {"S_xray": total({e: fx(e) for e in c})}
for key, col in [("n172", "S_n172"), ("n174", "S_n174"), ("nnat", "S_nnat")]:
    out[col] = total({"Al": bl["Al"], "O": bl["O"], "Yb": bl["Yb_in_" + key]})
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", newline="\n") as f:
    f.write("Q,S_xray,S_n172,S_n174,S_nnat\n")
    for i, q in enumerate(Q):
        f.write(f"{q:.2f}," + ",".join(f"{out[k][i]:.6f}" for k in ["S_xray", "S_n172", "S_n174", "S_nnat"]) + "\n")
print(f"wrote {a.out}: {len(at)} atoms, box {L:.3f} A, {len(frames)} frames, {time.time() - t0:.0f} s")
