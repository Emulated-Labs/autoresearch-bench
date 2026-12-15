#!/usr/bin/env python3
"""Measure everything the generator needs from one real image + instance mask.

Outputs a JSON stats file with:
  geometry   per-cell centerline length, radius, mean curvature, curvature wiggle (empirical samples)
  intensity  additive phase-contrast model: I = B + g(sum_i h(d_i)) + noise(d)
             h: lookup table over signed EDT distance to each cell (negative inside)
             g: monotone lookup correcting the additive sum in dense regions
  background smooth illumination field B: mean, std, correlation length
  noise      residual std per distance bin, lag autocorrelation, histogram shape
  layout     tile occupancy histogram, contact fraction, cluster sizes (for validation)

Usage: measure.py <image.tif> <mask.tif> <stats.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse import csgraph
from skimage import measure, morphology

D_MIN, D_MAX, D_BIN = -14.0, 40.0, 0.5
N_BINS = int(round((D_MAX - D_MIN) / D_BIN))
HAZE_SIGMAS = ()                        # (long-range glow is carried by the per-cell profile up to D_MAX)
RHO_SIGMA = 30.0                        # local density = G_rho * foreground; the cell profile depends on it
RHO_CENTERS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
N_RHO = len(RHO_CENTERS)
FAR = 42.0  # pixels beyond which a cell is assumed to have no influence


def signed_distance(local_mask: np.ndarray) -> np.ndarray:
    """Positive outside (EDT to the mask), negative inside (minus EDT to the outside)."""
    return ndi.distance_transform_edt(~local_mask) - ndi.distance_transform_edt(local_mask)


def skeleton_path(cell_mask: np.ndarray) -> np.ndarray | None:
    """Ordered (row, col) path along the longest geodesic of the cell's skeleton."""
    sk = morphology.skeletonize(cell_mask)
    pts = np.argwhere(sk)
    n = len(pts)
    if n < 5:
        return None
    index = -np.ones(sk.shape, dtype=np.int64)
    index[pts[:, 0], pts[:, 1]] = np.arange(n)
    rows, cols, w = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = pts[:, 0] + dr, pts[:, 1] + dc
        ok = (r2 >= 0) & (r2 < sk.shape[0]) & (c2 >= 0) & (c2 < sk.shape[1])
        j = np.where(ok, index[np.clip(r2, 0, sk.shape[0] - 1), np.clip(c2, 0, sk.shape[1] - 1)], -1)
        m = j >= 0
        rows.append(np.arange(n)[m]); cols.append(j[m]); w.append(np.full(m.sum(), np.hypot(dr, dc)))
    g = sparse.coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    d0 = csgraph.shortest_path(g, directed=False, indices=[0])[0]
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = csgraph.shortest_path(g, directed=False, indices=[a], return_predecessors=True)
    da, pred = da[0], pred[0]
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a:
        path.append(int(pred[path[-1]]))
    return pts[np.array(path)].astype(np.float64)


def resample(path: np.ndarray, step: float = 1.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 2 * step:
        return path
    t = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)


def cell_geometry(mask: np.ndarray, label: int, sl: tuple[slice, slice], edt_in: np.ndarray) -> dict | None:
    local = mask[sl] == label
    path = skeleton_path(local)
    if path is None or len(path) < 8:
        return None
    path = ndi.gaussian_filter1d(path, sigma=2.0, axis=0, mode="nearest")
    path = resample(path, 1.0)
    if len(path) < 8:
        return None
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = float(seg.sum())
    edt_cell = ndi.distance_transform_edt(local)   # per-cell: touching neighbours must not inflate the width
    r_local = edt_cell[np.round(path[:, 0]).astype(int).clip(0, local.shape[0] - 1),
                       np.round(path[:, 1]).astype(int).clip(0, local.shape[1] - 1)]
    k = max(2, len(path) // 10)
    radius = float(np.mean(r_local[k:-k])) if len(path) > 2 * k + 2 else float(np.mean(r_local))
    d = np.diff(path, axis=0)
    theta = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    kappa = np.gradient(ndi.gaussian_filter1d(theta, 4.0, mode="nearest"))
    kappa_s = ndi.gaussian_filter1d(kappa, 6.0, mode="nearest")
    end_to_end = float(np.linalg.norm(path[-1] - path[0]))
    return {
        "length": length, "radius": radius,
        "kappa_mean": float(kappa_s.mean()), "kappa_std": float(kappa_s.std()),
        "tortuosity": end_to_end / max(length, 1e-6),
        "area": int(local.sum()),
        "border": bool(sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == mask.shape[0] or sl[1].stop == mask.shape[1]),
    }


def normalized_smooth(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Masked Gaussian smoothing; regions far from any weighted pixel fall back to coarser scales."""
    out = np.full(values.shape, float(values[weight > 0].mean()))
    filled = np.zeros(values.shape, dtype=bool)
    for s in (sigma, sigma * 3, sigma * 9):
        num = ndi.gaussian_filter(values * weight, s, truncate=6.0)
        den = ndi.gaussian_filter(weight.astype(np.float64), s, truncate=6.0)
        ok = (den > 0.02) & ~filled
        out[ok] = num[ok] / den[ok]
        filled |= ok
    return out


def autocorr(res: np.ndarray, valid: np.ndarray, lags=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)) -> dict:
    out = {}
    v = res - res[valid].mean()
    var = float((v[valid] ** 2).mean())
    for lag in lags:
        m = valid[:, lag:] & valid[:, :-lag]
        cx = float((v[:, lag:][m] * v[:, :-lag][m]).mean()) / var
        m = valid[lag:, :] & valid[:-lag, :]
        cy = float((v[lag:, :][m] * v[:-lag, :][m]).mean()) / var
        out[str(lag)] = 0.5 * (cx + cy)
    return out


def fit_noise_mixture(ac: dict, std: float) -> dict:
    """Fit white + two Gaussian-correlated components to the autocorrelation curve."""
    from scipy.optimize import nnls
    lags = np.array([0] + [int(k) for k in ac]); corr = np.array([1.0] + list(ac.values()))
    sigmas = [1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0, 20.0, 30.0]
    A = np.stack([np.where(lags == 0, 1.0, 0.0)] + [np.exp(-lags ** 2 / (4 * s * s)) for s in sigmas], axis=1)
    w, _ = nnls(A, corr)
    comps = [{"sigma": 0.0, "var_frac": float(w[0])}] + [{"sigma": s, "var_frac": float(v)} for s, v in zip(sigmas, w[1:]) if v > 1e-4]
    total = sum(c["var_frac"] for c in comps)
    for c in comps:
        c["std"] = std * np.sqrt(c["var_frac"] / total)
    return {"components": comps, "fit_corr": (A @ w).tolist(), "lags": lags.tolist()}


def along_cell_profile(img_minus_model_body, mask, objects, edt_in, n_max=2000):
    """Brightness variation along each cell's axis: std of the smoothed axial profile."""
    cvs, corr1 = [], []
    for label, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        path = skeleton_path(mask[sl] == label)
        if path is None or len(path) < 30:
            continue
        path = resample(ndi.gaussian_filter1d(path, 2.0, axis=0, mode="nearest"), 1.0)
        rr = np.round(path[:, 0]).astype(int).clip(0, sl[0].stop - sl[0].start - 1) + sl[0].start
        cc = np.round(path[:, 1]).astype(int).clip(0, sl[1].stop - sl[1].start - 1) + sl[1].start
        prof = ndi.gaussian_filter1d(img_minus_model_body[rr, cc], 3.0, mode="nearest")[5:-5]
        cvs.append(float(prof.std()))
        p = prof - prof.mean()
        if len(p) > 20 and (p ** 2).mean() > 0:
            corr1.append(float((p[10:] * p[:-10]).mean() / (p ** 2).mean()))
    return {"axial_std_quantiles": [float(v) for v in np.quantile(cvs, [0.1, 0.5, 0.9])],
            "axial_corr_lag10": float(np.median(corr1))}


def main(image_path: str, mask_path: str, out_path: str, debug_dir: str | None = None) -> None:
    img = tifffile.imread(image_path).astype(np.float64)
    mask = tifffile.imread(mask_path).astype(np.int64)
    H, W = mask.shape
    fg = mask > 0
    edt_in = ndi.distance_transform_edt(fg)
    edt_out = ndi.distance_transform_edt(~fg)
    objects = ndi.find_objects(mask)

    # ---- geometry ---------------------------------------------------------------------------
    geoms = []
    for label, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        g = cell_geometry(mask, label, sl, edt_in)
        if g is not None:
            g["label"] = label
            geoms.append(g)
    interior = [g for g in geoms if not g["border"]]
    print(f"geometry: {len(geoms)} cells measured, {len(interior)} not touching the border")

    # ---- background field ---------------------------------------------------------------------
    far = edt_out > FAR
    B = normalized_smooth(img, far, sigma=60.0)
    B_far = B[far]
    print(f"background: mean {B_far.mean():.0f} std {B_far.std():.0f}; far pixels {far.mean():.3f}")
    # correlation of B at a few lags, for the GRF correlation length
    b_corr = {}
    bc = B - B_far.mean()
    for lag in (50, 100, 200, 400, 800):
        m = far[:, lag:] & far[:, :-lag]
        b_corr[str(lag)] = float((bc[:, lag:][m] * bc[:, :-lag][m]).mean() / (bc[far] ** 2).mean())

    # ---- additive intensity model: least squares over distance bins -------------------------------
    y = img - B
    rho = ndi.gaussian_filter(fg.astype(np.float64), RHO_SIGMA)
    rows, cols, vals = [], [], []
    pad = int(FAR) + 2
    for label, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
        local = mask[r0:r1, c0:c1] == label
        d = signed_distance(local)
        inside = (d >= D_MIN) & (d < D_MAX)
        rr, cc = np.nonzero(inside)
        pix = (rr + r0) * W + (cc + c0)
        bd = ((d[inside] - D_MIN) / D_BIN).astype(np.int64)
        # linear interpolation weights between the two nearest density bins
        t = np.clip((rho[rr + r0, cc + c0] - RHO_CENTERS[0]) / (RHO_CENTERS[1] - RHO_CENTERS[0]), 0, N_RHO - 1 - 1e-6)
        j0 = np.floor(t).astype(np.int64)
        w1 = t - j0
        rows += [pix, pix]
        cols += [bd + N_BINS * j0, bd + N_BINS * (j0 + 1)]
        vals += [1.0 - w1, w1]
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    N_PROF = N_BINS * N_RHO
    X = sparse.coo_matrix((vals, (rows, cols)), shape=(H * W, N_PROF)).tocsr()
    if HAZE_SIGMAS:
        haze = np.stack([ndi.gaussian_filter(fg.astype(np.float64), s) for s in HAZE_SIGMAS], axis=0)
        Hz = haze.reshape(len(HAZE_SIGMAS), -1).T
        X = sparse.hstack([X, sparse.csr_matrix(Hz)]).tocsr()
    n_par = N_PROF + len(HAZE_SIGMAS)
    XtX = (X.T @ X).toarray()
    Xty = X.T @ y.ravel()
    # smoothness across density bins (sparse intermediate densities borrow from their neighbours)
    Dm = np.zeros((N_BINS * (N_RHO - 1), n_par))
    for j in range(N_RHO - 1):
        for i in range(N_BINS):
            Dm[j * N_BINS + i, i + N_BINS * j] = 1.0
            Dm[j * N_BINS + i, i + N_BINS * (j + 1)] = -1.0
    lam = 0.02 * np.median(np.diag(XtX)[:N_PROF])
    coef = np.linalg.solve(XtX + lam * Dm.T @ Dm + 1e-6 * np.eye(n_par), Xty)
    h2d = coef[:N_PROF].reshape(N_RHO, N_BINS)
    h = h2d[np.argmin(np.abs(RHO_CENTERS - 0.1))]   # isolated-cell profile, for reference
    haze_coef = coef[N_PROF:]
    pred = np.asarray(X @ coef).reshape(H, W)
    if HAZE_SIGMAS:
        print(f"haze coefficients (sigma -> weight): {dict(zip(HAZE_SIGMAS, np.round(haze_coef).astype(int)))}")

    # monotone correction g of the additive sum (captures saturation in dense mats)
    covered = np.ones((H, W), dtype=bool)
    s_edges = np.quantile(pred[covered], np.linspace(0, 1, 41))
    s_edges = np.unique(s_edges)
    which = np.clip(np.searchsorted(s_edges, pred[covered], side="right") - 1, 0, len(s_edges) - 2)
    g_x, g_y = [], []
    for i in range(len(s_edges) - 1):
        m = which == i
        if m.sum() > 200:
            g_x.append(float(pred[covered][m].mean())); g_y.append(float(y[covered][m].mean()))
    model = np.where(covered, np.interp(pred, g_x, g_y), 0.0)
    res = y - model

    # context: local density of the foreground
    density = rho
    dense, isolated = density > 0.6, density < 0.25
    cell_density = ndi.mean(density, mask, index=np.arange(1, mask.max() + 1))
    # per-bin residual std (noise level as a function of distance to the nearest cell)
    d_global = np.where(fg, -edt_in, edt_out)
    bins = np.clip(((d_global - D_MIN) / D_BIN).astype(np.int64), 0, N_BINS - 1)
    noise_std = np.zeros(N_BINS); noise_mean = np.zeros(N_BINS); image_mean = np.zeros(N_BINS)
    for i in range(N_BINS):
        m = bins == i
        if m.sum() > 50:
            noise_std[i] = float(res[m].std()); noise_mean[i] = float(res[m].mean()); image_mean[i] = float(img[m].mean())
    image_mean_ctx = {}
    for name, ctx in (("dense", dense), ("isolated", isolated)):
        v = np.zeros(N_BINS)
        for i in range(N_BINS):
            m = (bins == i) & ctx
            if m.sum() > 50:
                v[i] = float(img[m].mean())
        image_mean_ctx[name] = v.tolist()
    res_far = res[far]
    q = np.quantile(res_far, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    print(f"model fit: residual std far {res_far.std():.0f}, inside cells {res[edt_in > 3].std():.0f}, "
          f"halo band {res[(edt_out > 0) & (edt_out < 6)].std():.0f}")
    ac_far = autocorr(res, far)
    ac_in = autocorr(res, edt_in > 3)

    # ---- layout statistics (validation only) -------------------------------------------------
    tile = 128
    occ = fg[: H // tile * tile, : W // tile * tile].reshape(H // tile, tile, W // tile, tile).mean(axis=(1, 3))
    contact = 0
    for shift in ((0, 1), (1, 0)):
        r = np.roll(mask, shift, axis=(0, 1))
        contact += int(((mask > 0) & (r > 0) & (mask != r)).sum())
    clusters = measure.label(ndi.binary_dilation(fg, iterations=2))
    csizes = np.bincount(clusters.ravel())[1:]
    cells_per_cluster = []
    for c in range(1, clusters.max() + 1):
        pass
    cl_of_cell = ndi.labeled_comprehension(clusters, mask, np.arange(1, mask.max() + 1), lambda v: np.bincount(v).argmax(), int, 0)
    cells_per_cluster = np.bincount(cl_of_cell)[1:]
    cells_per_cluster = cells_per_cluster[cells_per_cluster > 0]

    stats = {
        "shape": [H, W],
        "n_cells": int(mask.max()),
        "fg_fraction": float(fg.mean()),
        "geometry": {
            "cells": [{k: g[k] for k in ("length", "radius", "kappa_mean", "kappa_std")} for g in interior],
            "length": sorted(g["length"] for g in interior),
            "radius": sorted(g["radius"] for g in interior),
            "kappa_mean": sorted(g["kappa_mean"] for g in interior),
            "kappa_std": sorted(g["kappa_std"] for g in interior),
            "tortuosity": sorted(g["tortuosity"] for g in interior),
            "area": sorted(g["area"] for g in interior),
            "border_fraction": float(np.mean([g["border"] for g in geoms])),
        },
        "intensity": {
            "d_min": D_MIN, "d_max": D_MAX, "d_bin": D_BIN,
            "h": h.tolist(),
            "h2d": h2d.tolist(), "rho_centers": RHO_CENTERS.tolist(), "rho_sigma": RHO_SIGMA,
            "haze_sigmas": list(HAZE_SIGMAS), "haze_coef": haze_coef.tolist(),
            "g_x": g_x, "g_y": g_y,
            "noise_std_by_bin": noise_std.tolist(),
            "noise_mean_by_bin": noise_mean.tolist(),
            "image_mean_by_bin": image_mean.tolist(),
            "image_mean_by_bin_ctx": image_mean_ctx,
            "image_quantiles": {str(p): float(np.quantile(img, p)) for p in (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)},
            "cell_mean_offset_std": 0.0,
        },
        "background": {
            "mean": float(B_far.mean()), "std": float(B_far.std()), "corr": b_corr,
            "far_quantiles": [float(v) for v in np.quantile(img[far], [0.01, 0.1, 0.5, 0.9, 0.99])],
        },
        "noise": {
            "far_std": float(res_far.std()),
            "far_quantiles": [float(v) for v in q],
            "autocorr_far": ac_far, "autocorr_inside": ac_in,
            "mixture_far": fit_noise_mixture(ac_far, float(res_far.std())),
            "inside_std": float(res[edt_in > 3].std()),
        },
        "layout": {
            "tile": tile,
            "tile_occupancy_hist": np.histogram(occ, bins=10, range=(0, 1))[0].tolist(),
            "contact_pixels": contact,
            "contact_per_cell": contact / mask.max(),
            "n_clusters": int(len(cells_per_cluster)),
            "cells_per_cluster_quantiles": [float(v) for v in np.quantile(cells_per_cluster, [0.5, 0.75, 0.9, 0.99, 1.0])],
            "largest_cluster_cells": int(cells_per_cluster.max()),
        },
    }
    # per-cell mean intensity offset (cell-to-cell brightness variation), from residual inside cells
    body = np.where(fg, np.interp(-edt_in, D_MIN + D_BIN * (np.arange(N_BINS) + 0.5), h2d.mean(axis=0)), 0.0)
    stats["intensity"]["axial"] = along_cell_profile(res, mask, objects, edt_in)
    for g in geoms:
        g["density"] = float(cell_density[g["label"] - 1])
    stats["geometry"]["cells"] = [{k: g[k] for k in ("length", "radius", "kappa_mean", "kappa_std", "density")} for g in interior]
    stats["geometry"]["radius_by_context"] = {
        "dense": [float(np.quantile([g["radius"] for g in interior if g["density"] > 0.55] or [0], p)) for p in (0.1, 0.5, 0.9)],
        "isolated": [float(np.quantile([g["radius"] for g in interior if g["density"] < 0.3] or [0], p)) for p in (0.1, 0.5, 0.9)],
    }
    stats["geometry"]["tortuosity_by_context"] = {
        "dense": [float(np.quantile([g["tortuosity"] for g in interior if g["density"] > 0.55] or [0], p)) for p in (0.1, 0.5, 0.9)],
        "isolated": [float(np.quantile([g["tortuosity"] for g in interior if g["density"] < 0.3] or [0], p)) for p in (0.1, 0.5, 0.9)],
    }
    stats["geometry"]["length_by_context"] = {
        "dense": [float(np.quantile([g["length"] for g in interior if g["density"] > 0.55] or [0], p)) for p in (0.1, 0.5, 0.9)],
        "isolated": [float(np.quantile([g["length"] for g in interior if g["density"] < 0.3] or [0], p)) for p in (0.1, 0.5, 0.9)],
    }
    stats["intensity"]["body_depth"] = float(-body[edt_in > 2].mean())
    cell_res = ndi.mean(res, mask, index=np.arange(1, mask.max() + 1))
    stats["intensity"]["cell_mean_offset_std"] = float(np.std(cell_res))
    stats["intensity"]["cell_offsets"] = sorted(float(v) for v in cell_res[np.isfinite(cell_res)])
    hp = res - ndi.gaussian_filter(res, 2.0)
    stats["noise"]["highpass_std_far"] = float(hp[far].std())
    stats["noise"]["highpass_std_inside"] = float(hp[edt_in > 3].std())
    cell_mean_img = np.where(fg, np.nan_to_num(cell_res)[np.maximum(mask - 1, 0)], 0.0)
    stats["noise"]["inside_std_after_cell_mean"] = float((res - cell_mean_img)[edt_in > 3].std())
    print(f"highpass std far {stats['noise']['highpass_std_far']:.0f} inside {stats['noise']['highpass_std_inside']:.0f}; "
          f"inside std after cell mean {stats['noise']['inside_std_after_cell_mean']:.0f}")
    stats["intensity"]["cell_mean_offset_quantiles"] = [float(v) for v in np.quantile(cell_res, [0.05, 0.25, 0.5, 0.75, 0.95])]

    with open(out_path, "w") as f:
        json.dump(stats, f, indent=1)
    if debug_dir:
        import os
        os.makedirs(debug_dir, exist_ok=True)
        tifffile.imwrite(os.path.join(debug_dir, "model.tif"), (B + model).astype(np.float32))
        tifffile.imwrite(os.path.join(debug_dir, "residual.tif"), res.astype(np.float32))
        tifffile.imwrite(os.path.join(debug_dir, "background.tif"), B.astype(np.float32))
    gq = lambda k, p: np.quantile(stats["geometry"][k], p)
    print(f"length p10/50/90: {gq('length',.1):.0f} {gq('length',.5):.0f} {gq('length',.9):.0f}  "
          f"radius p10/50/90: {gq('radius',.1):.1f} {gq('radius',.5):.1f} {gq('radius',.9):.1f}")
    print(f"|kappa_mean| p50/90: {np.quantile(np.abs(stats['geometry']['kappa_mean']), [.5, .9])}  "
          f"kappa_std p50/90: {gq('kappa_std',.5):.4f} {gq('kappa_std',.9):.4f}")
    for j, rc in enumerate(RHO_CENTERS):
        print(f"h(d | rho={rc:.1f}): " + " ".join(f"{D_MIN + D_BIN * i:+.0f}:{v:.0f}" for i, v in enumerate(h2d[j]) if i % 6 == 0))
    print(f"axial: {stats['intensity']['axial']}, body depth {stats['intensity']['body_depth']:.0f}")
    print(f"noise mixture: {[(c['sigma'], round(c['std'])) for c in stats['noise']['mixture_far']['components']]}")
    print(f"g: {list(zip(np.round(g_x[::8]), np.round(g_y[::8])))}")
    print(f"noise far std {stats['noise']['far_std']:.0f}, inside {stats['noise']['inside_std']:.0f}, autocorr far {ac_far}")
    print(f"background corr {b_corr}")
    print(f"layout: tiles {stats['layout']['tile_occupancy_hist']}, contact/cell {stats['layout']['contact_per_cell']:.0f}, "
          f"clusters {stats['layout']['n_clusters']}, largest {stats['layout']['largest_cluster_cells']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
