#!/usr/bin/env python3
"""The chloride melts: MACE-MP-0 medium MD of each melt at 1173 K and its stated density,
then the Faber-Ziman X-ray S(Q) (k-space below 3.5 1/A, partial g(r) transform above 4.5 1/A, blended in between).

It reads inputs/chloride.json. About 300 atoms per melt, Langevin NVT,
4 fs steps, 4,200 steps per melt (the first 3 ps discarded).
Usage: python chloride.py [--steps N] [--dt FS] [--out PATH] [--model PATH]
"""
import argparse, json, os, time
import numpy as np

UNITS = {  # integer salt counts per repeat unit and number of units (about 300 atoms per melt)
    "S_LaK_20_80": ({"LaCl3": 1, "KCl": 4}, 25), "S_LaK_50_50": ({"LaCl3": 1, "KCl": 1}, 50),
    "S_LaNa_20_80": ({"LaCl3": 1, "NaCl": 4}, 25), "S_LaNa_50_50": ({"LaCl3": 1, "NaCl": 1}, 50),
    "S_LaMg_20_80": ({"LaCl3": 1, "MgCl2": 4}, 19), "S_LaMg_50_50": ({"LaCl3": 1, "MgCl2": 1}, 43),
    "S_LaNaMg_20_50_30": ({"LaCl3": 2, "NaCl": 5, "MgCl2": 3}, 11),
}
SALTS = {"LaCl3": {"La": 1, "Cl": 3}, "NaCl": {"Na": 1, "Cl": 1}, "KCl": {"K": 1, "Cl": 1}, "MgCl2": {"Mg": 1, "Cl": 2}}
RAD = {"La": 1.032, "Na": 1.02, "K": 1.38, "Mg": 0.72, "Cl": 1.81}
GRID = np.round(np.arange(50, 1501) / 100.0, 2)


def form_factors(cond):
    co = cond["xray_form_factor"]["coefficients_a1_a5_b1_b5_c"]

    def f(el, q):
        a, b, c = co[el][:5], co[el][5:10], co[el][10]
        s2 = (np.asarray(q, float) / (4 * np.pi)) ** 2
        return sum(ai * np.exp(-bi * s2) for ai, bi in zip(a, b)) + c
    return f


def build(col, n, seed=1):
    unit, nrep = UNITS[col]
    sym = []
    for s, k in unit.items():
        for el, m in SALTS[s].items():
            sym += [el] * (k * m * nrep)
    sym = np.array(sym); N = len(sym); L = (N / n) ** (1 / 3)
    rng = np.random.default_rng(seed); x = rng.random((N, 3)) * L
    rad = np.array([RAD[e] * 0.8 for e in sym]); dmin = rad[:, None] + rad[None, :]
    for _ in range(300):
        d = x[:, None, :] - x[None, :, :]; d -= L * np.round(d / L)
        rr = np.linalg.norm(d, axis=2) + np.eye(N) * 1e3
        ov = np.clip(dmin - rr, 0, None)
        if ov.max() < 1e-3:
            break
        x = (x + 0.5 * ((ov / rr)[:, :, None] * d).sum(axis=1)) % L
    return sym, x, L


def sq_from_frames(sym, frames, L, ff, q_split=(3.5, 4.5)):
    els = sorted(set(sym)); N = len(sym)
    c = {e: float(np.mean(sym == e)) for e in els}
    fav = sum(c[e] * ff(e, GRID) for e in els)
    kmax = q_split[1] + 0.3; nmax = int(np.ceil(kmax * L / (2 * np.pi)))
    g = np.arange(-nmax, nmax + 1)
    kv = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    kv = kv[(kv[:, 0] > 0) | ((kv[:, 0] == 0) & (kv[:, 1] > 0)) | ((kv[:, 0] == 0) & (kv[:, 1] == 0) & (kv[:, 2] > 0))]
    kvec = kv * (2 * np.pi / L); kmag = np.linalg.norm(kvec, axis=1)
    keep = (kmag > 0.3) & (kmag < kmax); kvec, kmag = kvec[keep], kmag[keep]
    Ik = np.zeros(len(kmag)); fk = {e: ff(e, kmag) for e in els}
    for X in frames:
        amp = np.zeros(len(kmag), complex)
        for e in els:
            amp += fk[e] * np.exp(1j * (X[sym == e] @ kvec.T)).sum(axis=0)
        Ik += np.abs(amp) ** 2 / N
    Ik /= len(frames)
    fk_av = sum(c[e] * ff(e, kmag) for e in els); f2k = sum(c[e] * ff(e, kmag) ** 2 for e in els)
    sk = (Ik - f2k) / fk_av ** 2
    w = np.exp(-0.5 * ((GRID[:, None] - kmag[None, :]) / 0.05) ** 2)
    s_k = (w @ sk) / np.maximum(w.sum(axis=1), 1e-12)
    edges = np.arange(0.0, L / 2, 0.01); rc = 0.5 * (edges[1:] + edges[:-1]); n = N / L ** 3
    win = np.sinc(rc / (L / 2)); tot_r = np.zeros_like(GRID)
    for i in els:
        for j in els:
            mi, mj = sym == i, sym == j
            hist = np.zeros(len(rc))
            for X in frames:
                d = X[mi][:, None, :] - X[mj][None, :, :]; d -= L * np.round(d / L)
                rr = np.linalg.norm(d, axis=2).ravel(); rr = rr[rr > 1e-6]
                hist += np.histogram(rr, bins=edges)[0]
            gij = hist / (len(frames) * mi.sum() * 4 * np.pi * rc ** 2 * 0.01 * (mj.sum() / L ** 3))
            sij = 4 * np.pi * n * np.trapezoid((rc ** 2 * (gij - 1.0) * win)[None, :] * np.sinc(np.outer(GRID, rc) / np.pi), rc, axis=1)
            tot_r += c[i] * c[j] * ff(i, GRID) * ff(j, GRID) * sij
    s_r = tot_r / fav ** 2
    t = np.clip((GRID - q_split[0]) / (q_split[1] - q_split[0]), 0, 1)
    return 1.0 + (1 - t) * s_k + t * s_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4200); ap.add_argument("--dt", type=float, default=4.0)
    ap.add_argument("--out", default="/tmp/reference/chloride.csv")
    ap.add_argument("--model", default="/opt/models/mace-mp-0-medium.model")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs", "chloride.json"))
    a = ap.parse_args()
    cond = json.load(open(a.data)); ff = form_factors(cond); T = cond["temperature_K"]
    import torch
    torch.set_num_threads(4)
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from mace.calculators import mace_mp
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model=a.model, default_dtype="float32", device=dev)
    cols = [m["column"] for m in cond["melts"]]
    out = {}
    t_all = time.time()
    for m in cond["melts"]:
        col = m["column"]
        sym, x, L = build(col, m["number_density_per_A3"])
        at = Atoms(symbols=list(sym), positions=x, cell=[L, L, L], pbc=True); at.calc = calc
        MaxwellBoltzmannDistribution(at, temperature_K=T, rng=np.random.default_rng(2))
        dyn = Langevin(at, a.dt * units.fs, temperature_K=T, friction=0.01 / units.fs, rng=np.random.default_rng(3))
        t0 = time.time(); neq = int(round(3000.0 / a.dt)); frames = []
        dyn.run(neq)
        dyn.attach(lambda: frames.append(at.get_positions(wrap=True).copy()), interval=20)
        dyn.run(max(a.steps - neq, 20))
        out[col] = sq_from_frames(sym, frames, L, ff)
        print(f"{col}: N={len(at)} L={L:.2f} A, {len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", newline="\n") as f:  # rewritten after each melt (flat S = 1 for melts not done yet)
            f.write("Q," + ",".join(cols) + "\n")
            for i, q in enumerate(GRID):
                f.write(f"{q:.2f}," + ",".join(f"{out.get(c, np.ones(len(GRID)))[i]:.6f}" for c in cols) + "\n")
    print(f"total {time.time() - t_all:.0f} s on {dev}")


if __name__ == "__main__":
    main()
