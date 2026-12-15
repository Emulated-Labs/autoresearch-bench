#!/usr/bin/env python3
"""Refine the reference's molecular-dynamics structures against each material's given X-ray S(k) by
reverse Monte Carlo, then predict the material's held-out curves from the refined structures.

    python3 refine.py FRAMES_DIR OUTPUT_CSV [--base PREDICTIONS_CSV]

FRAMES_DIR holds <material>.npz for each material refined, with `types` (each atom's element),
`frames` (positions in A, frames x atoms x 3, the last the latest) and `L` (the cubic box, A), as
the reference's runs save them. Every column of the materials not refined is taken as it is from --base
(the reference's predictions by default).

The fit is in real space, through the grader's own transform (/app/metric.py): the model's D(r)
for the X-ray weights, made linear in the pair-distance histograms, against the measured X-ray
D(r) on r = 1.2 to 10 A in steps of 0.02 A. A move displaces one atom by up to 0.1 A along each
axis and is refused if it brings two atoms closer than 0.95 times the closest pair of their kinds
in the MD frames. Moves are accepted by Metropolis on

    chi^2 = sum_r [D_model(r) - D_meas(r)]^2 / (2 sigma^2) + lam * sum_{pair, bin} [H - H_md]^2 / (H_md + 1),

with sigma = 0.01 x rms(D_meas) x sqrt(number of r), and the second term a prior that holds every
partial histogram, in 0.1 A bins, near its MD average (lam = 2). Without the prior the fit to the
X-ray improves as much and the neutron prediction gets much worse (`--prior 0`, and `--random-start`
to start from random atoms). Each material is refined four
times from four MD frames, 300 moves per atom each, and the partial histograms of the second half
of each run are averaged into the prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, "/app")
import metric  # noqa: E402

DATA = Path("/app/data")
DR = 0.02
RS = np.round(np.arange(120, 1001, 2) / 100.0, 2)
KMAX = 20.0
SETTINGS = {"moves_per_atom": 300, "sigma_fraction": 0.01, "step": 0.1, "lam": 2.0, "runs": 4}


def form_factor(coefficients, k):
    s2 = (k / (4 * np.pi)) ** 2
    return coefficients["c"] + sum(a * np.exp(-b * s2) for a, b in zip(coefficients["a"], coefficients["b"]))


def weights(elements, fractions, probe, k, family, lengths=None):
    """W_p(k) = w_a w_b / <w>^2 for each unordered pair p of elements."""
    if probe == "xray":
        w = {e: form_factor(family["xray_form_factors"][e], k) for e in elements}
    else:
        w = {e: np.full_like(k, lengths[e]) for e in elements}
    mean = sum(fractions[e] * w[e] for e in elements)
    return {(a, b): w[a] * w[b] / mean**2 for i, a in enumerate(elements) for b in elements[i:]}


def linear_map(types, L, elements, fractions, W, k, rho):
    """S(k) - 1 = sum_p H_p @ A_p - B, with H_p the histogram of unordered pair distances."""
    N = len(types)
    nb = int(L / 2 / DR)
    rc = (np.arange(nb) + 0.5) * DR
    sinc = np.sinc(np.outer(rc, k) / np.pi)
    A = np.zeros((len(W), nb, len(k)))
    B = np.zeros(len(k))
    for p, (a, b) in enumerate(W):
        same = int(np.sum(types == a)) if a == b else 0
        A[p] = (2.0 / N) * sinc * W[(a, b)][None, :] * (same / (same - 1) if a == b else 1.0)
        B += (1 if a == b else 2) * fractions[a] * fractions[b] * W[(a, b)] * 4 * np.pi * rho * (
            sinc * (rc**2 * DR)[:, None]
        ).sum(0)
    return A, B, rc


def histograms(X, kind, pair, L, nb):
    H = np.zeros((pair.max() + 1, nb))
    for i in range(len(X) - 1):
        d = X[i + 1 :] - X[i]
        d -= L * np.round(d / L)
        bins = (np.sqrt((d * d).sum(1)) / DR).astype(int)
        ok = bins < nb
        np.add.at(H, (pair[kind[i], kind[i + 1 :][ok]], bins[ok]), 1)
    return H


@njit
def run(X, kind, pair, L, G, D, Dm, inv2s2, dmin, nmoves, step, seed, Hs, every, Hc, Hc0, wc, lam, dr):
    """The Monte Carlo. Hs[0] is the current histogram and Hs[1] the sum of its snapshots."""
    np.random.seed(seed)
    N = X.shape[0]
    nb = G.shape[1]
    nr = G.shape[2]
    chi = 0.0
    for q in range(nr):
        chi += (D[q] - Dm[q]) ** 2 * inv2s2
    accepted = 0
    snapshots = 0
    dD = np.zeros(nr)
    old = np.empty(N, np.int64)
    new_bins = np.empty(N, np.int64)
    for move in range(nmoves):
        i = np.random.randint(N)
        new = X[i] + (np.random.random(3) * 2 - 1) * step
        for c in range(3):
            new[c] = new[c] % L
        ok = True
        for j in range(N):
            if j == i:
                old[j] = -1
                new_bins[j] = -1
                continue
            r2o = 0.0
            r2n = 0.0
            for c in range(3):
                d = X[j, c] - X[i, c]
                d -= L * np.round(d / L)
                r2o += d * d
                d = X[j, c] - new[c]
                d -= L * np.round(d / L)
                r2n += d * d
            rn = np.sqrt(r2n)
            if rn < dmin[kind[i], kind[j]]:
                ok = False
                break
            old[j] = int(np.sqrt(r2o) / dr)
            new_bins[j] = int(rn / dr)
        if not ok:
            continue
        for q in range(nr):
            dD[q] = 0.0
        for j in range(N):
            if j == i or old[j] == new_bins[j]:
                continue
            p = pair[kind[i], kind[j]]
            if old[j] < nb:
                for q in range(nr):
                    dD[q] -= G[p, old[j], q]
            if new_bins[j] < nb:
                for q in range(nr):
                    dD[q] += G[p, new_bins[j], q]
        trial = 0.0
        for q in range(nr):
            trial += (D[q] + dD[q] - Dm[q]) ** 2 * inv2s2
        prior = 0.0
        if lam > 0:
            for j in range(N):
                if j == i or old[j] == new_bins[j]:
                    continue
                p = pair[kind[i], kind[j]]
                co = old[j] // 5
                cn = new_bins[j] // 5
                if co == cn:
                    continue
                if co < Hc.shape[1]:
                    prior += wc[p, co] * (1.0 - 2.0 * (Hc[p, co] - Hc0[p, co]))
                    Hc[p, co] -= 1
                if cn < Hc.shape[1]:
                    prior += wc[p, cn] * (1.0 + 2.0 * (Hc[p, cn] - Hc0[p, cn]))
                    Hc[p, cn] += 1
            trial += lam * prior
        if trial <= chi or np.random.random() < np.exp(chi - trial):
            chi = trial - lam * prior
            accepted += 1
            for q in range(nr):
                D[q] += dD[q]
            for j in range(N):
                if j == i:
                    continue
                p = pair[kind[i], kind[j]]
                if old[j] < nb:
                    Hs[0, p, old[j]] -= 1
                if new_bins[j] < nb:
                    Hs[0, p, new_bins[j]] += 1
            for c in range(3):
                X[i, c] = new[c]
        elif lam > 0:
            for j in range(N):
                if j == i or old[j] == new_bins[j]:
                    continue
                p = pair[kind[i], kind[j]]
                co = old[j] // 5
                cn = new_bins[j] // 5
                if co == cn:
                    continue
                if co < Hc.shape[1]:
                    Hc[p, co] += 1
                if cn < Hc.shape[1]:
                    Hc[p, cn] -= 1
        if every > 0 and move % every == 0 and move >= nmoves // 2:
            for p in range(Hs.shape[1]):
                for b in range(nb):
                    Hs[1, p, b] += Hs[0, p, b]
            snapshots += 1
    return accepted, chi, snapshots


def refine(material, frames_file, materials, settings=SETTINGS, random_start=False):
    """The material's predicted columns from four refinements, and the fit to its X-ray."""
    spec = materials["materials"][material]
    family = materials["families"][spec["family"]]
    saved = np.load(frames_file, allow_pickle=True)
    types = np.array([str(t) for t in saved["types"]])
    frames = saved["frames"]
    L = float(saved["L"])
    elements = sorted(set(types))
    N = len(types)
    fractions = {e: float(np.mean(types == e)) for e in elements}
    rho = N / L**3
    kind = np.array([elements.index(t) for t in types])
    pairs = [(a, b) for i, a in enumerate(elements) for b in elements[i:]]
    pair = -np.ones((len(elements), len(elements)), int)
    for p, (a, b) in enumerate(pairs):
        pair[elements.index(a), elements.index(b)] = pair[elements.index(b), elements.index(a)] = p
    k = metric.window(KMAX)
    A, B, rc = linear_map(types, L, elements, fractions, weights(elements, fractions, "xray", k, family), k, rho)
    T = (2.0 / np.pi) * 0.01 * np.sin(np.outer(RS, k)) * (k * np.sinc(k / KMAX))[None, :]
    G = np.ascontiguousarray(np.einsum("pbk,rk->pbr", A, T))
    D0 = -T @ B
    nb = A.shape[1]
    H_md = np.mean([histograms(f % L, kind, pair, L, nb) for f in frames[:: max(1, len(frames) // 10)]], axis=0)
    k_meas, s_meas = metric.read_curve(DATA / spec["given"]["xray"])
    Dm = T @ (np.interp(k, k_meas, s_meas) - 1.0)
    dmin = np.zeros((len(elements), len(elements)))
    for a in range(len(elements)):
        for b in range(len(elements)):
            seen = np.nonzero(H_md[pair[a, b]] > 0)[0]
            dmin[a, b] = 0.95 * rc[seen[0]] if len(seen) else 1.0
    sigma = settings["sigma_fraction"] * np.sqrt(np.mean(Dm**2)) * np.sqrt(len(RS))
    ncb = nb // 5
    coarse = lambda h: h[:, : ncb * 5].reshape(h.shape[0], ncb, 5).sum(2)  # noqa: E731
    Hc0 = coarse(H_md)
    spacing = 10 if len(frames) >= 40 else 5
    H_sum = np.zeros_like(H_md)
    for run_index in range(settings["runs"]):
        X = (frames[-1 - spacing * run_index] % L).copy()
        if random_start:
            X = np.random.default_rng(run_index + 1).random((N, 3)) * L
            dmin = np.minimum(dmin, 1.0)
        H = histograms(X, kind, pair, L, nb)
        D = np.einsum("pb,pbr->r", H, G) + D0
        Hs = np.zeros((2,) + H.shape)
        Hs[0] = H
        _, _, snapshots = run(
            X, kind, pair, L, G, D, Dm, 1.0 / (2 * sigma**2), dmin, settings["moves_per_atom"] * N,
            settings["step"], run_index + 1, Hs, N, coarse(H).astype(float), Hc0, 1.0 / (Hc0 + 1.0),
            settings["lam"], DR,
        )
        H_sum += Hs[1] / max(snapshots, 1)
    H_refined = H_sum / settings["runs"]
    fit = np.einsum("pb,pbr->r", H_refined, G) + D0
    columns = {}
    for column, target in spec["predict"].items():
        W = weights(elements, fractions, target["probe"], metric.GRID, family, target.get("scattering_lengths_fm"))
        A_out, B_out, _ = linear_map(types, L, elements, fractions, W, metric.GRID, rho)
        columns[column] = 1.0 + sum(H_refined[p] @ A_out[p] for p in range(len(pairs))) - B_out
    return columns, float(np.linalg.norm(fit - Dm) / np.linalg.norm(Dm))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parent.parent / "reference_predictions.csv")
    parser.add_argument("--only", nargs="*", help="refine these materials alone")
    parser.add_argument("--processes", type=int, default=8, help="materials refined at once (default 8)")
    parser.add_argument("--prior", type=float, default=SETTINGS["lam"], help="lam, the weight of the MD prior (default 2)")
    parser.add_argument("--runs", type=int, default=SETTINGS["runs"], help="refinements of each material (default 4)")
    parser.add_argument(
        "--random-start", action="store_true",
        help="start from atoms placed at random instead of MD frames, and let moves bring atoms to 1 A of each other",
    )
    arguments = parser.parse_args()
    settings = {**SETTINGS, "lam": arguments.prior, "runs": arguments.runs}
    materials = json.loads((DATA / "materials.json").read_text())
    columns = metric.read_predictions(arguments.base)
    chosen = [
        material
        for material, spec in materials["materials"].items()
        if "xray" in spec["given"]
        and (arguments.frames / f"{material}.npz").is_file()
        and (not arguments.only or material in arguments.only)
    ]
    with ProcessPoolExecutor(arguments.processes) as pool:
        jobs = {
            m: pool.submit(refine, m, arguments.frames / f"{m}.npz", materials, settings, arguments.random_start)
            for m in chosen
        }
        for material, job in jobs.items():
            refined, fit = job.result()
            columns.update(refined)
            print(f"{material}: R_chi of the refined model to its X-ray {fit:.4f}", flush=True)
    with open(arguments.output, "w") as handle:
        handle.write(",".join(metric.HEADER) + "\n")
        for i, k in enumerate(metric.GRID):
            handle.write(f"{k:.2f}," + ",".join(f"{columns[name][i]:.6f}" for name in metric.COLUMNS) + "\n")


if __name__ == "__main__":
    main()
