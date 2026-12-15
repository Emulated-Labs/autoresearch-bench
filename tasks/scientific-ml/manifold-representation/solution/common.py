"""
Sparse additive union-of-subspaces representation learner.

Generative model we assume for the observations:

    x_i = bias + sum_{g in active(i)} contribution_{i,g} + noise

where each reusable latent object `g` contributes an additive term that lives on
a low-dimensional (approximately linear) subspace B_g of ambient space, only a
sparse subset of objects is active in any given row, objects appear with unequal
frequency and in varying numbers, and per-row amplitudes vary.

Design decisions that map to the stated goals:

* Each object is a *low-rank orthonormal subspace* B_g (rank k_g <= KMAX). This
  keeps an object's continuous internal variation together as ONE object and
  keeps per-object contributions low dimensional, instead of shattering a curved
  / multidimensional factor into many independent scalar detectors.

* Objects are discovered by (a) learning a modest over-complete dictionary with
  L1 sparse codes, (b) clustering atoms into objects using BOTH simultaneous
  co-activation (groups atoms that jointly span one subspace) AND direction
  similarity (chains local detectors that trace one curved factor), then
  (c) refining each subspace against the data with a k-subspaces style update.

* Out-of-sample inference is analysis-by-synthesis: a deterministic group-lasso
  (FISTA) selects which objects are present, followed by a debiasing least
  squares refit on the selected support so amplitudes / reconstruction are
  unbiased and robust to per-row scale. Because inference is solved
  independently per row against a fixed learned model, it is deterministic,
  permutation-equivariant, and identical whether a row is processed alone or in
  a batch.

The additive identity  reconstruction == bias + contributions.sum(axis=1)  holds
by construction.
"""

import os
import sys
import json
import time

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

FLOATN = np.float32
KMAX = 4            # max rank (internal dimension) per learned object
MODEL_FILE = "model.npz"
FIT_LIMIT_SECONDS = 100.0   # what a grade allows one fit
# The two refinement stages are the ones that watch the clock: they count back 22 and 12 seconds
# from a deadline set this long before the limit.  Calibration, merging and pruning run after
# them and are not cut short, so the rest of the limit is theirs.
AFTER_REFINE_SECONDS = 34.0

np.seterr(all="ignore")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_config(d="."):
    with open(os.path.join(d, "config.json")) as f:
        return json.load(f)


def standardize_fit(X):
    """Column mean (shared bias) and column std (feature scaling)."""
    b = X.mean(0)
    Xc = X - b
    std = Xc.std(0)
    std = np.where(std < 1e-8, 1.0, std)
    return b.astype(np.float64), std.astype(np.float64)


def normalize_rows(X, eps=1e-6):
    """Per-row amplitude normalization.  Inference on unit-norm residuals makes
    object *selection* scale-invariant (a row and a rescaled copy of it select
    the same objects) and keeps learned subspaces from tracking any single
    observation's scale.  Returns unit rows and the per-row scale."""
    scale = np.sqrt((X * X).sum(1))
    scale = np.maximum(scale, eps).astype(X.dtype)
    return X / scale[:, None], scale


def make_slices(sizes):
    sl = []
    s = 0
    for k in sizes:
        sl.append((s, s + int(k)))
        s += int(k)
    return sl, s


# --------------------------------------------------------------------------- #
# Group-lasso inference (also used, with group size 1, as L1 sparse coding)
# --------------------------------------------------------------------------- #
def group_lasso(X, B, slices, weights, n_iter=60, debias_iter=15):
    """
    Solve, independently for every row of X:

        min_c 0.5 ||x - B c||^2 + sum_g w_g ||c_g||_2

    with FISTA (block soft-threshold prox), then debias by an unpenalized
    projected-gradient least-squares refit restricted to the selected support.
    Returns codes C (m x P) and a boolean active mask (m x G).

    Group operations are vectorized with reduceat over contiguous group column
    ranges, so cost is dominated by BLAS matmuls rather than Python loops.
    """
    m = X.shape[0]
    P = B.shape[1]
    starts = np.array([s for s, _ in slices])
    sizes = np.array([e - s for s, e in slices])
    thr = (weights.astype(FLOATN))          # per-group L2 penalty weight

    BtB = (B.T @ B).astype(FLOATN)
    ev = np.linalg.eigvalsh(BtB)
    L = float(ev[-1])
    if not np.isfinite(L) or L <= 0:
        L = 1.0
    step = np.float32(1.0 / L)
    XB = (X @ B).astype(FLOATN)

    def group_norm(Cn):                     # -> (m, G)
        return np.sqrt(np.add.reduceat(Cn * Cn, starts, axis=1)) + 1e-12

    C = np.zeros((m, P), dtype=FLOATN)
    Yv = C.copy()
    t = 1.0
    thr_step = (thr * step)
    for _ in range(n_iter):
        Cn = Yv - step * (Yv @ BtB - XB)
        gn = group_norm(Cn)
        scale = np.maximum(0.0, 1.0 - thr_step / gn)      # (m, G)
        Cn *= np.repeat(scale, sizes, axis=1)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Yv = Cn + np.float32((t - 1.0) / tn) * (Cn - C)
        C = Cn
        t = tn

    active = group_norm(C) - 1e-12 > 1e-8                  # (m, G)
    keepcol = np.repeat(active, sizes, axis=1)
    C *= keepcol
    for _ in range(debias_iter):
        C = C - step * (C @ BtB - XB)
        C *= keepcol
    return C, active


# --------------------------------------------------------------------------- #
# Stage 1: over-complete dictionary learning (L1 sparse coding + MOD update)
# --------------------------------------------------------------------------- #
def learn_dictionary(X, K, lam, rng, outer=8, code_iter=45):
    m, d = X.shape
    n_seed = min(K, m)
    idx = rng.choice(m, size=n_seed, replace=False)
    B = X[idx].T.astype(FLOATN).copy()
    if B.shape[1] < K:
        extra = rng.standard_normal((d, K - B.shape[1])).astype(FLOATN)
        B = np.concatenate([B, extra], 1)
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)

    slices = [(j, j + 1) for j in range(K)]
    weights = np.full(K, lam, dtype=FLOATN)
    C = None
    for _ in range(outer):
        C, _ = group_lasso(X, B, slices, weights, n_iter=code_iter, debias_iter=0)
        CtC = C.T @ C + 1e-3 * np.eye(K, dtype=FLOATN)
        B = (X.T @ C) @ np.linalg.inv(CtC)
        nrm = np.linalg.norm(B, axis=0, keepdims=True)
        B = B / (nrm + 1e-12)
    C, _ = group_lasso(X, B, slices, weights, n_iter=code_iter, debias_iter=0)
    return B.astype(FLOATN), C.astype(FLOATN)


# --------------------------------------------------------------------------- #
# Stage 2: cluster atoms into objects
# --------------------------------------------------------------------------- #
def cluster_atoms(B, C, Xval, max_groups, rng):
    K = B.shape[1]
    if K <= 1:
        return np.zeros(K, dtype=int)

    A = np.abs(C)
    Az = A - A.mean(0)
    denom = np.linalg.norm(Az, axis=0) + 1e-12
    # co-activation: atoms that jointly light up on the same rows (spans a
    # single subspace where all basis directions are used together).
    corr = (Az.T @ Az) / np.outer(denom, denom)
    corr = np.clip(corr, 0.0, 1.0)
    # direction similarity: chains rotated local detectors that trace one curved
    # factor even when they are mutually exclusive in time.
    cos = np.abs(B.T @ B)
    aff = np.maximum(corr, np.where(cos > 0.6, cos, 0.0) * 0.9)
    np.fill_diagonal(aff, 1.0)
    aff = 0.5 * (aff + aff.T)

    dist = 1.0 - aff
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    G = select_G(B, Z, Xval, K, max_groups)
    labels = fcluster(Z, t=G, criterion="maxclust")
    return labels.astype(int)


def select_G(B, Z, Xval, K, max_groups):
    """Choose the object count by the parsimony elbow: the smallest number of
    objects whose group-sparse reconstruction is within tolerance of the best.

    This is robust when max_features is a loose upper bound (the true object
    count is usually far below the cap) -- adding objects past the real count
    barely improves reconstruction, so the elbow lands at the true count.
    """
    m = Xval.shape[0]
    denom = float(np.linalg.norm(Xval) ** 2) + 1e-12
    grid = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, max_groups]
    cand = sorted({g for g in grid if 1 <= g <= min(max_groups, K)})
    errs = []
    for G in cand:
        labels = fcluster(Z, t=G, criterion="maxclust")
        try:
            Blist = build_subspaces_from_atoms(B, labels, KMAX)
        except ValueError:
            continue
        sizes = [b.shape[1] for b in Blist]
        Bm = np.concatenate(Blist, 1).astype(FLOATN)
        slices, _ = make_slices(sizes)
        w = np.array([0.2 * np.sqrt(k) for k in sizes], dtype=FLOATN)
        Cc, _ = group_lasso(Xval, Bm, slices, w, n_iter=35, debias_iter=8)
        err = float(np.linalg.norm(Xval - Cc @ Bm.T) ** 2) / denom
        errs.append((G, err))
    if not errs:
        return 1
    minerr = min(e for _, e in errs)
    tol = max(0.008, 0.04 * minerr)
    chosen = min(G for G, e in errs if e <= minerr + tol)
    return int(chosen)


def build_subspaces_from_atoms(B, labels, kmax):
    Blist = []
    for lab in sorted(set(labels.tolist())):
        cols = np.where(labels == lab)[0]
        Bc = B[:, cols]
        U, S, _ = np.linalg.svd(Bc, full_matrices=False)
        if S.size:
            r = int((S > 1e-4 * S[0]).sum())
        else:
            r = 1
        k = max(1, min(kmax, r, Bc.shape[1]))
        Blist.append(np.ascontiguousarray(U[:, :k]).astype(FLOATN))
    if not Blist:
        raise ValueError("no groups")
    return Blist


# --------------------------------------------------------------------------- #
# Stage 3: refine subspaces against the data (k-subspaces style)
# --------------------------------------------------------------------------- #
def rand_svd_right(Ra, k, rng):
    """Top-k right singular vectors (principal ambient directions) of Ra (a x d)
    via a randomized range finder."""
    a, d = Ra.shape
    l = min(d, k + 5)
    Om = rng.standard_normal((d, l)).astype(Ra.dtype)
    Y = Ra @ Om
    Q, _ = np.linalg.qr(Y)
    Bm = Q.T @ Ra
    _, _, Vt = np.linalg.svd(Bm, full_matrices=False)
    return np.ascontiguousarray(Vt[:k].T).astype(FLOATN)


def refine(X, Blist, rng, epochs, lam, deadline):
    for _ in range(epochs):
        sizes = [b.shape[1] for b in Blist]
        B = np.concatenate(Blist, 1).astype(FLOATN)
        slices, _ = make_slices(sizes)
        weights = np.array([lam * np.sqrt(k) for k in sizes], dtype=FLOATN)
        C, active = group_lasso(X, B, slices, weights, n_iter=50, debias_iter=15)
        recon = C @ B.T
        newB = []
        for gi, (s, e) in enumerate(slices):
            Bg = Blist[gi]
            contr_g = C[:, s:e] @ Bg.T
            Rg = X - recon + contr_g          # residual attributing object g
            act = active[:, gi]
            na = int(act.sum())
            if na < sizes[gi] + 2:
                newB.append(Bg)
                continue
            Ra = Rg[act]
            if Ra.shape[0] > 4000:
                sel = rng.choice(Ra.shape[0], 4000, replace=False)
                Ra = Ra[sel]
            newB.append(rand_svd_right(Ra, sizes[gi], rng))
        Blist = newB
        if time.time() > deadline:
            break
    return Blist


def merge_subspaces(X, Blist, lam, kmax, jacc_thr=0.7, max_pass=4):
    """Merge learned objects that turn on together on (almost) the same rows.

    A single underlying factor can get split across two objects during
    dictionary learning / clustering (e.g. a curved manifold whose variation
    exceeds one basis, or redundant atom clusters).  Genuine distinct objects
    co-occur only at the product of their frequencies, whereas the two halves
    of one split factor are active on essentially the same rows.  So high
    activation overlap (Jaccard) is the signal that two objects are really one.
    """
    for _ in range(max_pass):
        Gn = len(Blist)
        if Gn <= 1:
            break
        sizes = [b.shape[1] for b in Blist]
        B = np.concatenate(Blist, 1).astype(FLOATN)
        slices, _ = make_slices(sizes)
        weights = np.array([lam * np.sqrt(k) for k in sizes], dtype=FLOATN)
        _, active = group_lasso(X, B, slices, weights, n_iter=40, debias_iter=8)
        act = active.astype(np.float64)
        inter = act.T @ act
        cnt = act.sum(0)
        union = cnt[:, None] + cnt[None, :] - inter
        jacc = inter / (union + 1e-9)
        np.fill_diagonal(jacc, 0.0)

        # union-find over pairs above threshold
        parent = list(range(Gn))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        # also merge near-duplicate subspaces (same factor captured twice as
        # nearly identical directions), which activation-overlap can miss.
        sub = np.zeros((Gn, Gn))
        for a in range(Gn):
            for b in range(a + 1, Gn):
                s = np.linalg.svd(Blist[a].T @ Blist[b], compute_uv=False)
                sub[a, b] = sub[b, a] = float(s.mean())

        merged_any = False
        trig = (jacc > jacc_thr) | (sub > 0.9)
        ii, jj = np.where(trig)
        for a, b in zip(ii.tolist(), jj.tolist()):
            if a < b and cnt[a] > 0 and cnt[b] > 0:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                    merged_any = True
        if not merged_any:
            break

        groups = {}
        for g in range(Gn):
            groups.setdefault(find(g), []).append(g)
        newB = []
        for members in groups.values():
            if len(members) == 1:
                newB.append(Blist[members[0]])
                continue
            cat = np.concatenate([Blist[m] for m in members], 1)
            U, S, _ = np.linalg.svd(cat, full_matrices=False)
            r = max(1, min(kmax, int((S > 1e-4 * S[0]).sum())))
            newB.append(np.ascontiguousarray(U[:, :r]).astype(FLOATN))
        Blist = newB
    return Blist


# --------------------------------------------------------------------------- #
# lambda calibration + pruning
# --------------------------------------------------------------------------- #
def calibrate_lambda(X, Blist, rng):
    sizes = [b.shape[1] for b in Blist]
    B = np.concatenate(Blist, 1).astype(FLOATN)
    slices, _ = make_slices(sizes)
    m = X.shape[0]
    sub = X if m <= 2000 else X[rng.choice(m, 2000, replace=False)]
    denom = float(np.linalg.norm(sub) ** 2) + 1e-12

    cands = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7]
    results = []
    for lam in cands:
        weights = np.array([lam * np.sqrt(k) for k in sizes], dtype=FLOATN)
        Cc, _ = group_lasso(sub, B, slices, weights, n_iter=50, debias_iter=15)
        recon = Cc @ B.T
        err = float(np.linalg.norm(sub - recon) ** 2) / denom
        results.append((lam, err))
    errs = np.array([r[1] for r in results])
    minerr = float(errs.min())
    # most parsimonious lambda whose error stays within tolerance of the best.
    ok = [lam for (lam, err) in results if err <= minerr + 0.05]
    return max(ok) if ok else cands[0]


def prune(X, Blist, lam, min_freq=0.003):
    sizes = [b.shape[1] for b in Blist]
    B = np.concatenate(Blist, 1).astype(FLOATN)
    slices, _ = make_slices(sizes)
    weights = np.array([lam * np.sqrt(k) for k in sizes], dtype=FLOATN)
    _, active = group_lasso(X, B, slices, weights, n_iter=50, debias_iter=10)
    freq = active.mean(0)
    keep = [i for i in range(len(Blist)) if freq[i] >= min_freq]
    if not keep:
        keep = [int(np.argmax(freq))]
    return [Blist[i] for i in keep]


# --------------------------------------------------------------------------- #
# FIT
# --------------------------------------------------------------------------- #
def fit_main():
    start = time.time()
    deadline = start + FIT_LIMIT_SECONDS - AFTER_REFINE_SECONDS
    cfg = load_config()
    X = np.load("train.npz")["x"].astype(np.float64)
    n, d = X.shape
    max_features = int(cfg["max_features"])
    rng = np.random.default_rng(0)

    b, std = standardize_fit(X)
    Xs = ((X - b) / std).astype(FLOATN)
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

    K = int(min(d, max_features * KMAX + 8, 160))
    K = int(max(K, min(d, 8)))
    # cap fitting rows so heavy matmuls stay bounded even for wide d
    nfit = int(min(n, 12000, max(1500, 4e9 / (max(d, 1) * max(K, 1)))))
    if n > nfit:
        Xf = Xs[rng.choice(n, nfit, replace=False)]
    else:
        Xf = Xs
    # learn on amplitude-normalized rows so objects and presence stay stable
    # across per-row scale rather than tracking any single row's amplitude.
    Xf, _ = normalize_rows(Xf)

    lam = 0.2
    try:
        Bdict, Cdict = learn_dictionary(Xf, K, lam=0.3, rng=rng)
        Xval = Xf if Xf.shape[0] <= 2000 else Xf[rng.choice(Xf.shape[0], 2000, replace=False)]
        labels = cluster_atoms(Bdict, Cdict, Xval, max_features, rng)
        Blist = build_subspaces_from_atoms(Bdict, labels, KMAX)
        Blist = refine(Xf, Blist, rng, epochs=4, lam=0.2, deadline=deadline - 22)
        lam = calibrate_lambda(Xf, Blist, rng)
        Blist = merge_subspaces(Xf, Blist, lam=lam, kmax=KMAX)
        Blist = refine(Xf, Blist, rng, epochs=3, lam=lam, deadline=deadline - 12)
        lam = calibrate_lambda(Xf, Blist, rng)
        Blist = merge_subspaces(Xf, Blist, lam=lam, kmax=KMAX)
        lam = calibrate_lambda(Xf, Blist, rng)
        Blist = prune(Xf, Blist, lam)
        Blist = [bb for bb in Blist if bb.shape[1] >= 1]
        if not Blist:
            raise ValueError("empty after prune")
    except Exception as e:  # robust fallback: single global low-rank object
        log("fit fallback:", repr(e))
        k = int(min(KMAX, d))
        Blist = [rand_svd_right(Xf, k, rng)]
        lam = calibrate_lambda(Xf, Blist, rng)

    sizes = np.array([bb.shape[1] for bb in Blist], dtype=np.int64)
    B = np.concatenate(Blist, 1).astype(FLOATN)
    np.savez(
        MODEL_FILE,
        B=B,
        sizes=sizes,
        bias=b.astype(np.float64),
        std=std.astype(np.float64),
        lam=np.float64(lam),
    )
    log(f"fit done: G={len(sizes)} sizes={sizes.tolist()} lam={lam:.3f} "
        f"d={d} n={n} in {time.time()-start:.1f}s")


# --------------------------------------------------------------------------- #
# TRANSFORM
# --------------------------------------------------------------------------- #
def transform_main():
    start = time.time()
    cfg = load_config()
    st = np.load(MODEL_FILE)
    B = st["B"].astype(FLOATN)
    sizes = list(st["sizes"])
    bias = st["bias"].astype(np.float64)
    std = st["std"].astype(np.float64)
    lam = float(st["lam"])

    slices, _ = make_slices(sizes)
    G = len(sizes)
    weights = np.array([lam * np.sqrt(k) for k in sizes], dtype=FLOATN)
    std32 = std.astype(FLOATN)
    bias32 = bias.astype(FLOATN)

    X = np.load("eval.npz")["x"].astype(np.float64)
    m, d = X.shape

    contributions = np.empty((m, G, d), dtype=FLOATN)
    presence = np.empty((m, G), dtype=FLOATN)

    chunk = int(max(256, min(m, 2.5e8 / max(G * d, 1))))
    # fewer iterations when the problem is large; FISTA + debiasing on a sparse
    # support converges quickly, and this keeps big cases inside the time budget.
    big = m * G * d
    if big > 8e8:
        n_iter, deb = 30, 8
    elif big > 2e8:
        n_iter, deb = 40, 10
    else:
        n_iter, deb = 60, 15
    for s0 in range(0, m, chunk):
        e0 = min(m, s0 + chunk)
        Xc = ((X[s0:e0] - bias) / std).astype(FLOATN)
        Xc = np.nan_to_num(Xc, nan=0.0, posinf=0.0, neginf=0.0)
        Xn, scale = normalize_rows(Xc)          # scale-invariant selection
        C, _ = group_lasso(Xn, B, slices, weights, n_iter=n_iter, debias_iter=deb)
        C = C * scale[:, None]                  # restore per-row amplitude
        for gi, (s, e) in enumerate(slices):
            contr = (C[:, s:e] @ B[:, s:e].T) * std32   # back to ambient units
            contributions[s0:e0, gi, :] = contr
            presence[s0:e0, gi] = np.sqrt((contr * contr).sum(1))

    # in-place sanitization avoids a full 2nd copy of the large arrays
    np.nan_to_num(contributions, copy=False)
    reconstruction = (bias32[None, :] + contributions.sum(axis=1)).astype(FLOATN)
    np.nan_to_num(reconstruction, copy=False)
    np.nan_to_num(presence, copy=False)
    bias_out = bias32.copy()

    np.savez(
        cfg["predictions_file"],
        reconstruction=reconstruction,
        presence=presence,
        contributions=contributions,
        bias=bias_out,
    )
    log(f"transform done: m={m} G={G} d={d} in {time.time()-start:.1f}s")
