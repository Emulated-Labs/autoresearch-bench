#!/usr/bin/env python3
"""Generate a synthetic phase-contrast image of curved rod bacteria plus its exact instance mask.

Everything quantitative comes from a stats file produced by measure.py on a real image + mask:
cell length / radius / curvature (bootstrapped jointly per cell), the additive intensity model
(per-cell signed-distance profile h, colony haze, monotone correction g), per-cell and axial
brightness variation, the illumination field and the spatially correlated noise mixture.

Layout: colony regions ("mats") are filled with lanes: the first lane of a colony follows its
edge or a streamline of a nematic director field, every further lane is a parallel offset of an
existing one that is relaxed around obstacles and cut where it kinks or leaves the colony (which
produces the fingerprint-like domains and defects of real colonies). Lanes are cut into
end-to-end cells. Outside the mats, isolated cells with their own curvature are placed and can
spawn a stack of parallel neighbours (bundles). Neighbouring cells may share a boundary, as in
the reference annotation, but every pixel carries exactly one label.

Usage: generate.py --stats synth/stats_real.json --out out/synth_0 --shape 2056 2056 --n-cells 1024
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

MARGIN = 128          # cells are placed on a canvas larger than the image, then cropped, so they cross the border
PAD = 42              # render pad around a cell's bounding box (>= D_MAX of the profile)
STEP = 1.0            # centerline sampling step (px)
KAPPA_MAX = 0.03      # curvature clamp (1/px)


# ----------------------------------------------------------------------------------------------
# random fields
# ----------------------------------------------------------------------------------------------
def smooth_field(shape, sigma, rng, anisotropy=1.0) -> np.ndarray:
    """Unit-variance Gaussian random field with correlation scale sigma."""
    n = rng.standard_normal(shape)
    f = ndi.gaussian_filter(n, (sigma * anisotropy, sigma / anisotropy), mode="reflect")
    return (f - f.mean()) / (f.std() + 1e-12)


def smooth_noise_1d(n, sigma, rng) -> np.ndarray:
    if n < 2:
        return np.zeros(n)
    v = ndi.gaussian_filter1d(rng.standard_normal(n + 2 * int(3 * sigma) + 2), sigma, mode="reflect")
    v = v[int(3 * sigma) + 1: int(3 * sigma) + 1 + n]
    return (v - v.mean()) / (v.std() + 1e-12)


class Director:
    """Nematic orientation field theta(y, x) in (-pi/2, pi/2] from a smoothed random Q-tensor."""

    def __init__(self, shape, sigma, rng):
        a = smooth_field(shape, sigma, rng)
        b = smooth_field(shape, sigma, rng)
        norm = np.hypot(a, b) + 1e-9
        self.c2, self.s2 = a / norm, b / norm
        self.shape = shape

    def angle(self, y, x) -> float:
        i = min(max(int(round(y)), 0), self.shape[0] - 1)
        j = min(max(int(round(x)), 0), self.shape[1] - 1)
        return 0.5 * math.atan2(self.s2[i, j], self.c2[i, j])


# ----------------------------------------------------------------------------------------------
# cell shapes
# ----------------------------------------------------------------------------------------------
class Shapes:
    """Joint bootstrap of (length, radius, kappa_mean, kappa_std) from the measured cells."""

    def __init__(self, stats, rng, length_scale: float = 1.0, width_scale: float = 1.0):
        self.cells = stats["geometry"]["cells"]
        self.rng = rng
        # multipliers on the bootstrapped geometry: 1 reproduces the measured recording
        self.length_scale, self.width_scale = length_scale, width_scale
        dens = lambda c: c.get("density", 0.5)
        dense = [c for c in self.cells if dens(c) > 0.55]
        mid = [c for c in self.cells if 0.3 <= dens(c) <= 0.6]
        sparse = [c for c in self.cells if dens(c) < 0.45]
        self.pools = {"mat": dense if len(dense) >= 30 else self.cells,
                      "bundle": mid if len(mid) >= 30 else self.cells,
                      "free": sparse if len(sparse) >= 30 else self.cells}
        # widths depend on the annotation context: isolated cells are drawn wider than mat cells
        iso = [c["radius"] for c in self.cells if dens(c) < 0.3]
        self.radii = {"mat": [c["radius"] for c in dense] or [c["radius"] for c in self.cells],
                      "bundle": [c["radius"] for c in mid] or [c["radius"] for c in self.cells],
                      "free": iso if len(iso) >= 8 else [c["radius"] for c in sparse]}

    def sample(self, context: str | None = None) -> dict:
        pool = self.pools.get(context, self.cells)
        c = pool[self.rng.integers(len(pool))]
        r = self.rng
        radii = self.radii.get(context)
        radius = float(r.choice(radii)) if radii else c["radius"]
        if context in ("mat", "bundle"):
            radius += 0.2
        return {
            "length": c["length"] * self.length_scale * math.exp(r.normal(0, 0.10)) + 2.0,   # skeleton stops ~1 px short of each cap centre
            "radius": max(2.5, radius * self.width_scale * math.exp(r.normal(0, 0.05))),
            "kappa_mean": (c["kappa_mean"] + r.normal(0, 0.0008)) * r.choice([-1, 1]),
            "kappa_std": c["kappa_std"] * math.exp(r.normal(0, 0.15)),
        }


def integrate_heading(start, theta, kappa, step=STEP) -> np.ndarray:
    """Centerline points (n+1, 2) as (y, x) from a start point, initial heading and curvature per step."""
    th = theta + np.concatenate([[0.0], np.cumsum(kappa) * step])
    pts = np.empty((len(th), 2))
    pts[0] = start
    dy, dx = np.sin(th[:-1]) * step, np.cos(th[:-1]) * step
    pts[1:, 0] = start[0] + np.cumsum(dy)
    pts[1:, 1] = start[1] + np.cumsum(dx)
    return pts


def free_centerline(start, theta, shape: dict, rng, split=None) -> np.ndarray:
    """A cell with its own mean curvature and smooth curvature wiggle, grown both ways from start."""
    n = max(4, int(round(shape["length"] / STEP)))
    kappa = shape["kappa_mean"] + shape["kappa_std"] * (1.0 * smooth_noise_1d(n, 5.0, rng) + 0.5 * smooth_noise_1d(n, 25.0, rng))
    kappa = np.clip(kappa, -KAPPA_MAX, KAPPA_MAX)
    a = int(round(n * (rng.uniform(0.3, 0.7) if split is None else split)))
    back = integrate_heading(start, theta + math.pi, -kappa[:a][::-1], STEP)[::-1]
    fwd = integrate_heading(start, theta, kappa[a:], STEP)
    return np.concatenate([back[:-1], fwd])


def streamline(director: Director, start, theta0, length, rng, kappa_dev=0.003) -> np.ndarray:
    """Follow the director field from start for `length` px, split randomly before/after the seed."""
    n = max(4, int(round(length / STEP)))
    dev = np.clip(kappa_dev * smooth_noise_1d(n, 7.0, rng), -KAPPA_MAX, KAPPA_MAX)
    a = int(round(n * rng.uniform(0.25, 0.75)))

    def walk(p0, th, steps, dev_part):
        pts = [np.array(p0, dtype=float)]
        for k in range(steps):
            y, x = pts[-1]
            phi = director.angle(y, x)
            if math.cos(phi - th) < 0:
                phi += math.pi
            dth = (phi - th + math.pi) % (2 * math.pi) - math.pi
            dth = max(-KAPPA_MAX * STEP, min(KAPPA_MAX * STEP, dth)) + dev_part[k] * STEP
            th = th + dth
            pts.append(pts[-1] + STEP * np.array([math.sin(th), math.cos(th)]))
        return np.array(pts)

    back = walk(start, theta0 + math.pi, a, -dev[:a][::-1])[::-1]
    fwd = walk(start, theta0, n - a, dev[a:])
    return np.concatenate([back[:-1], fwd])


def resample(path, step=STEP):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    if t[-1] < 2 * step:
        return path
    u = np.arange(0.0, t[-1] + 1e-9, step)
    return np.stack([np.interp(u, t, path[:, 0]), np.interp(u, t, path[:, 1])], axis=1)


def headings(path):
    d = np.gradient(path, axis=0)
    return np.unwrap(np.arctan2(d[:, 0], d[:, 1]))


def offset_child(parent_pts, delta, length, rng, s0=None, kappa_noise=0.0015) -> np.ndarray:
    """A cell lying exactly parallel to `parent_pts` at signed normal distance delta. Its window
    along the parent is random (or centred on parent index s0); where the child is longer than the
    parent it is extended with the parent's end curvature."""
    th = ndi.gaussian_filter1d(headings(parent_pts), 2.0, mode="nearest")
    normal = np.stack([-np.cos(th), np.sin(th)], axis=1)
    off = resample(parent_pts + delta * normal, STEP)
    n_p = len(off)
    n = max(4, int(round(length / STEP)))
    if s0 is None:
        s0 = rng.uniform(0.15, 0.85) * (n_p - 1)
    else:
        s0 = s0 * (n_p - 1) / max(len(parent_pts) - 1, 1)
    a = int(round(n * rng.uniform(0.3, 0.7)))
    start = int(round(s0)) - a
    end = start + n
    th_o = ndi.gaussian_filter1d(headings(off), 3.0, mode="nearest")
    kap = np.gradient(th_o) / STEP
    pieces = []
    if start < 0:
        m = -start
        k = np.full(m, kap[:10].mean()) + kappa_noise * smooth_noise_1d(m, 7.0, rng)
        ext = integrate_heading(off[0], th_o[0] + math.pi, -k, STEP)[::-1]
        pieces.append(ext[:-1])
    pieces.append(off[max(start, 0):min(end, n_p)])
    if end > n_p:
        m = end - n_p
        k = np.full(m, kap[-10:].mean()) + kappa_noise * smooth_noise_1d(m, 7.0, rng)
        ext = integrate_heading(off[-1], th_o[-1], k, STEP)
        pieces.append(ext[1:])
    pts = np.concatenate(pieces)
    if len(pts) >= 4:
        k_all = np.abs(np.gradient(ndi.gaussian_filter1d(headings(pts), 3.0, mode="nearest"))) / STEP
        if k_all.max() > 0.025:   # a stack curling into a ring: refuse (the bundle stops here)
            return None
    return pts if len(pts) >= 4 else off


# ----------------------------------------------------------------------------------------------
# rasterisation
# ----------------------------------------------------------------------------------------------
def tube_distance(pts, r_max, pad, canvas_shape):
    """Distance from pixels of the padded bounding box to the polyline, plus the arc length of the
    nearest point. Pixels farther than r_max + pad get inf. Returns (r0, c0, dist, arc) or None."""
    lo = np.floor(pts.min(axis=0) - r_max - pad).astype(int)
    hi = np.ceil(pts.max(axis=0) + r_max + pad).astype(int) + 1
    r0, c0 = max(lo[0], 0), max(lo[1], 0)
    r1, c1 = min(hi[0], canvas_shape[0]), min(hi[1], canvas_shape[1])
    if r1 - r0 < 3 or c1 - c0 < 3:
        return None
    # candidate pixels: a thick rasterised polyline (superset of the band we need)
    stamp = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
    poly = np.round(pts[:, ::-1] - [c0, r0]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(stamp, [poly], False, 1, thickness=int(math.ceil(2 * (r_max + pad))) + 3, lineType=cv2.LINE_8)
    yy, xx = np.nonzero(stamp)
    P = np.stack([yy + r0, xx + c0], axis=1).astype(np.float32)
    Q = pts[::3] if len(pts) > 6 else pts
    if not np.array_equal(Q[-1], pts[-1]):
        Q = np.vstack([Q, pts[-1]])
    Q = Q.astype(np.float32)
    A, B = Q[:-1], Q[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-6)
    seg_len = np.sqrt(L2)
    seg_start = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]]).astype(np.float32)
    best = np.full(len(P), np.inf, dtype=np.float32)
    arc = np.zeros(len(P), dtype=np.float32)
    chunk = max(1, int(4e6 // max(len(P), 1)))
    for s in range(0, len(A), chunk):
        a, ab, l2 = A[s:s + chunk], AB[s:s + chunk], L2[s:s + chunk]
        PA = P[:, None, :] - a[None]
        t = np.clip((PA * ab[None]).sum(-1) / l2[None], 0.0, 1.0)
        D = PA - t[..., None] * ab[None]
        d2 = (D ** 2).sum(-1)
        j = np.argmin(d2, axis=1)
        rows = np.arange(len(P))
        dmin = np.sqrt(d2[rows, j])
        better = dmin < best
        best[better] = dmin[better]
        arc[better] = seg_start[s + j[better]] + t[rows, j][better] * seg_len[s + j[better]]
    dist = np.full(stamp.shape, np.inf, dtype=np.float32)
    arc_img = np.zeros(stamp.shape, dtype=np.float32)
    dist[yy, xx] = best
    arc_img[yy, xx] = arc
    return r0, c0, dist, arc_img


class Cell:
    __slots__ = ("pts", "radius", "r_profile", "label", "kind", "offset", "axial", "z")

    def __init__(self, pts, radius, r_profile, kind):
        self.pts, self.radius, self.r_profile, self.kind = pts, radius, r_profile, kind
        self.label = 0
        self.z = 0.0          # height: a cell with a larger z lies on top where two overlap

    def radius_at(self, arc):
        s = np.clip(arc / STEP, 0, len(self.r_profile) - 1)
        return self.r_profile[s.astype(int)]


class Canvas:
    def __init__(self, shape, rng):
        self.shape = shape
        self.labels = np.zeros(shape, dtype=np.int32)
        self.cells: list[Cell] = []
        self.rng = rng

    def coarse_overlap(self, pts, r_check) -> bool:
        """Fast superset test: a thick OpenCV polyline (rounded up) against the occupancy map."""
        lo = np.floor(pts.min(axis=0) - r_check - 2).astype(int)
        hi = np.ceil(pts.max(axis=0) + r_check + 2).astype(int) + 1
        r0, c0 = max(lo[0], 0), max(lo[1], 0)
        r1, c1 = min(hi[0], self.shape[0]), min(hi[1], self.shape[1])
        if r1 - r0 < 3 or c1 - c0 < 3:
            return True
        view = self.labels[r0:r1, c0:c1]
        if not view.any():
            return False
        stamp = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
        poly = np.round(pts[:, ::-1] - [c0, r0]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(stamp, [poly], False, 1, thickness=max(1, int(2 * r_check) - 3), lineType=cv2.LINE_8)
        return bool(view[stamp > 0].any())

    def try_place(self, pts, shape, kind, gap, trim=True, min_len=60.0, keep_frac=0.7, tolerance=0.0) -> Cell | None:
        """Place the cell if it overlaps nothing. With trim=True a blocked cell is cut down to its
        longest free stretch (if at least min_len px). With tolerance > 0 a thin overlap (that share
        of the cell's area) is allowed and the contested pixels stay with the earlier cell, the way
        touching cells share a boundary in the reference masks."""
        r = shape["radius"]
        n = len(pts)
        arc = np.arange(n) * STEP
        end_dist = np.minimum(arc, arc[-1] - arc)
        taper = np.minimum(1.0, 0.93 + 0.07 * end_dist / (1.0 * r))
        r_profile = r * taper * (1.0 + 0.01 * smooth_noise_1d(n, 12.0, self.rng))
        if not trim and self.coarse_overlap(pts, r_profile.max() + gap):
            return None
        cell = Cell(pts, r, r_profile, kind)
        td = tube_distance(pts, r * 1.1, 2, self.shape)
        if td is None:
            return None
        r0, c0, dist, arc = td
        rr = cell.radius_at(arc)
        check = dist < rr + gap
        view = self.labels[r0:r0 + dist.shape[0], c0:c0 + dist.shape[1]]
        mask = dist < rr
        blocked = view[check] > 0
        if blocked.any() and tolerance > 0 and (view[mask] > 0).sum() <= tolerance * mask.sum():
            free = mask & (view == 0)
            if free.sum() < 20:
                return None
            cell.label = len(self.cells) + 1
            view[free] = cell.label
            self.cells.append(cell)
            return cell
        if blocked.any():
            if not trim:
                return None
            arcs = np.sort(arc[check][blocked])
            total = STEP * (len(pts) - 1)
            edges = np.concatenate([[0.0], arcs, [total]])
            runs = np.diff(edges)
            k = int(np.argmax(runs))
            margin = r + gap + 1.5
            a, b = edges[k] + margin, edges[k + 1] - margin
            if k == 0:
                a = 0.0
            if k == len(runs) - 1:
                b = total
            if b - a < max(min_len, keep_frac * total):
                return None
            sub = pts[int(round(a / STEP)): int(round(b / STEP)) + 1]
            if len(sub) < 4:
                return None
            shape2 = dict(shape, length=b - a)
            return self.try_place(sub, shape2, kind, gap, trim=False, tolerance=tolerance)
        if mask.sum() < 20:
            return None
        cell.label = len(self.cells) + 1
        view[mask] = cell.label
        self.cells.append(cell)
        return cell


# ----------------------------------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------------------------------

def build_lanes(mat, director: Director, shapes: Shapes, rng, min_len=45.0, max_len=700.0, waviness=3.0, log=print):
    """Lanes of the dense mat. The first lane in each region is a streamline of the director field;
    every further lane is an exact parallel offset of an existing lane (one cell width plus a small
    gap away), cut where it leaves the mat, runs into another lane or kinks (the cusp of an offset
    curve on the concave side, which is how fans and half-integer defects appear), and extended
    along the field at its ends. Returns a list of (points, radius)."""
    H, W = mat.shape
    body = np.zeros((H, W), dtype=np.uint8)
    lanes, queue = [], []
    mat_yx = np.argwhere(mat)

    def in_mat(p):
        y, x = p
        return 1 <= y < H - 1 and 1 <= x < W - 1 and bool(mat[int(y), int(x)])

    def hit(p, th, r):
        n = np.array([-math.cos(th), math.sin(th)])
        for q in (p, p + (r - 0.3) * n, p - (r - 0.3) * n):
            y, x = q
            if not (0 <= y < H and 0 <= x < W) or body[int(y), int(x)]:
                return True
        return False

    def field_walk(p0, th, r, steps, wave=0.008):
        pts = [np.array(p0, dtype=float)]
        dev = wave * smooth_noise_1d(steps, 25.0, rng)
        for k in range(steps):
            y, x = pts[-1]
            phi = director.angle(y, x)
            if math.cos(phi - th) < 0:
                phi += math.pi
            dth = (phi - th + math.pi) % (2 * math.pi) - math.pi
            th = th + max(-KAPPA_MAX * STEP, min(KAPPA_MAX * STEP, dth)) + dev[k] * STEP
            nxt = pts[-1] + STEP * np.array([math.sin(th), math.cos(th)])
            if not in_mat(nxt) or hit(nxt, th, r):
                break
            pts.append(nxt)
        return np.array(pts)

    def extend(pts, r, steps=200):
        th = headings(pts)
        a = field_walk(pts[0], th[0] + math.pi, r, steps)[::-1]
        b = field_walk(pts[-1], th[-1], r, steps)
        return np.concatenate([a[:-1], pts, b[1:]])

    closed = set()

    def accept(pts, r, is_closed=False):
        if STEP * (len(pts) - 1) < min_len:
            return False
        lanes.append((pts, r))
        queue.append(len(lanes) - 1)
        if is_closed:
            closed.add(len(lanes) - 1)
        poly = np.round(pts[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
        # OpenCV draws thickness t as t+1 px wide; keep the body about 1 px inside the true width
        cv2.polylines(body, [poly], False, 1, thickness=max(1, int(round(2 * r)) - 2), lineType=cv2.LINE_8)
        return True

    def relax(off, r, iters=6):
        """Push the candidate lane out of other lanes' bodies (like a cell sliding into the free
        channel), smoothing after every push. Returns the relaxed curve and its clearance."""
        req = r - 0.3   # body raster half-width is ~r-0.5, so this allows ~0.8 px overlap: shared boundaries
        lo = np.floor(off.min(axis=0) - 3 * r - 4).astype(int)
        hi = np.ceil(off.max(axis=0) + 3 * r + 4).astype(int) + 1
        r0, c0 = max(lo[0], 0), max(lo[1], 0)
        r1, c1 = min(hi[0], H), min(hi[1], W)
        if r1 - r0 < 3 or c1 - c0 < 3:
            return off, np.zeros(len(off))
        sub = body[r0:r1, c0:c1]
        if not sub.any():
            return off, np.full(len(off), np.inf)
        edt, (iy, ix) = ndi.distance_transform_edt(sub == 0, return_indices=True)

        def lookup(o):
            yy = np.clip(np.round(o[:, 0]).astype(int) - r0, 0, r1 - r0 - 1)
            xx = np.clip(np.round(o[:, 1]).astype(int) - c0, 0, c1 - c0 - 1)
            return yy, xx

        for _ in range(iters):
            yy, xx = lookup(off)
            e = edt[yy, xx]
            push = e < req
            if not push.any():
                break
            near = np.stack([iy[yy, xx] + r0, ix[yy, xx] + c0], axis=1).astype(float)
            vec = off - near
            norm = np.linalg.norm(vec, axis=1) + 1e-6
            step = np.where(push, (req - e), 0.0)
            off = off + (vec / norm[:, None]) * step[:, None]
            off = ndi.gaussian_filter1d(off, 2.5, axis=0, mode="nearest")
            off = resample(off, STEP)
            if len(off) < 4:
                return off, np.zeros(len(off))
        yy, xx = lookup(off)
        return off, edt[yy, xx]

    def propagate(li, side):
        ppts, pr = lanes[li]
        r = shapes.sample("mat")["radius"]
        gap = 0.0 if rng.random() < 0.6 else rng.uniform(0.0, 0.6)
        delta = side * (pr + r + gap - 0.8)
        th_p = ndi.gaussian_filter1d(headings(ppts), 2.0, mode="nearest")
        normal = np.stack([-np.cos(th_p), np.sin(th_p)], axis=1)
        wobble = waviness * smooth_noise_1d(len(ppts), 30.0, rng)
        off = resample(ppts + (delta + wobble)[:, None] * normal, STEP)
        if len(off) < 4:
            return
        off, clearance = relax(off, r)
        if len(off) < 4:
            return
        th_o = ndi.gaussian_filter1d(headings(off), 3.0, mode="nearest")
        kap = np.abs(np.gradient(th_o)) / STEP
        ok = np.array([in_mat(p) and clearance[i] >= r - 1.5 and kap[i] < 0.04 for i, p in enumerate(off)])
        if li in closed and ok.all():
            accept(off, r, is_closed=True)
            return
        # runs of usable points
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 4:
                piece = extend(off[a:b], r)
                accept(piece, r)

    # seed lanes: the inset contour of every colony (cells lie tangential to the colony edge)
    # plus a few interior streamlines of the director field (swirl domains)
    from skimage import measure as skmeasure
    comp, n_comp = ndi.label(mat)
    for ci in range(1, n_comp + 1):
        cm = comp == ci
        area = int(cm.sum())
        if area < 40000:
            continue
        sm = ndi.gaussian_filter(cm.astype(np.float64), 5.0)
        for contour in skmeasure.find_contours(sm, 0.5):
            if len(contour) < 80:
                continue
            r = shapes.sample("mat")["radius"]
            c = ndi.gaussian_filter1d(contour, 6.0, axis=0, mode="wrap")
            c = resample(c, STEP)
            th = headings(c)
            normal = np.stack([-np.cos(th), np.sin(th)], axis=1)
            probe = c[len(c) // 2] + 4.0 * normal[len(c) // 2]
            sign = 1.0 if in_mat(probe) else -1.0
            lane = resample(c + sign * (r + 1.5) * normal, STEP)
            th_l = ndi.gaussian_filter1d(headings(lane), 3.0, mode="nearest")
            kap = np.abs(np.gradient(th_l)) / STEP
            ok = np.array([in_mat(p) and not hit(p, th_l[i], r) and kap[i] < 0.02 for i, p in enumerate(lane)])
            if ok.all():
                accept(lane, r, is_closed=True)
            else:
                edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
                for a, b in zip(edges[::2], edges[1::2]):
                    if b - a >= 4:
                        accept(lane[a:b], r)
        inner = ndi.distance_transform_edt(cm) > 40
        if inner.any():
            iyx = np.argwhere(inner)
            for _ in range(max(1, area // 150000)):
                seed = iyx[rng.integers(len(iyx))].astype(float)
                r = shapes.sample("mat")["radius"]
                th = director.angle(*seed)
                if hit(seed, th, r):
                    continue
                a = field_walk(seed, th + math.pi, r, int(max_len / 2))[::-1]
                b = field_walk(seed, th, r, int(max_len / 2))
                accept(np.concatenate([a[:-1], b]) if len(a) > 1 else b, r)

    tries = 0
    while tries < 6000:
        tries += 1
        if queue:
            li = queue.pop(0)
            for side in (-1.0, 1.0):
                propagate(li, side)
        else:
            free = mat_yx[body[mat_yx[:, 0], mat_yx[:, 1]] == 0]
            if len(free) == 0:
                break
            seed = free[rng.integers(len(free))].astype(float)
            r = shapes.sample("mat")["radius"]
            th = director.angle(*seed)
            if hit(seed, th, r):
                continue
            a = field_walk(seed, th + math.pi, r, int(max_len / 2))[::-1]
            b = field_walk(seed, th, r, int(max_len / 2))
            accept(np.concatenate([a[:-1], b]) if len(a) > 1 else b, r)
            if body[mat].mean() > 0.97:
                break
    ll = np.array([STEP * (len(p) - 1) for p, _ in lanes]) if lanes else np.zeros(1)
    log(f"lanes: {len(lanes)} lanes, lane body covers {body[mat].mean():.3f} of the mat, "
        f"lane length p10/50/90 {np.percentile(ll, [10, 50, 90]).round(0)}")
    return lanes


def place_lane_cells(canvas: Canvas, lanes, shapes: Shapes, rng):
    """Cut every lane into end-to-end cells with small end gaps. The number of cells in a lane is
    chosen from a sampled cell length so that no tiny leftover pieces appear."""
    cells = []
    n_try = 0
    for pts, r in lanes:
        total = STEP * (len(pts) - 1)
        if total < 30.0:
            continue
        sh = shapes.sample("mat")
        n_cells = max(1, int(round(total / (1.2 * sh["length"] + 2 * r + 2.0))))
        n_cells = max(n_cells, int(math.ceil(total / 240.0)))
        end_gaps = [rng.uniform(0.3, 2.5) for _ in range(n_cells - 1)]
        L_each = (total - 2 * r * (n_cells - 1) - sum(end_gaps)) / n_cells
        if L_each < 25.0:
            n_cells, L_each, end_gaps = 1, total, []
        s = 0.0
        for k in range(n_cells):
            sh = shapes.sample("mat")
            sh["radius"] = r * math.exp(rng.normal(0, 0.02))
            i0, i1 = int(round(s / STEP)), int(round((s + L_each) / STEP))
            sub = pts[i0:i1 + 1]
            if len(sub) >= 4:
                sh["length"] = STEP * (len(sub) - 1)
                cell = canvas.try_place(sub, sh, "mat", gap=0.0, keep_frac=0.6, tolerance=0.3)
                n_try += 1
                if cell is not None:
                    cells.append(cell)
            if k < n_cells - 1:
                s += L_each + 2 * r + end_gaps[k]
    print(f"lane cells: {len(cells)} placed of {n_try} tried", flush=True)
    return cells


def inside_fraction(pts, region):
    yy = np.clip(np.round(pts[:, 0]).astype(int), 0, region.shape[0] - 1)
    xx = np.clip(np.round(pts[:, 1]).astype(int), 0, region.shape[1] - 1)
    return region[yy, xx].mean()


def crosses_image(pts, canvas_shape):
    return (((pts[:, 0] > MARGIN) & (pts[:, 0] < canvas_shape[0] - MARGIN) &
             (pts[:, 1] > MARGIN) & (pts[:, 1] < canvas_shape[1] - MARGIN)).any())


def layout(canvas: Canvas, shapes: Shapes, stats, n_target, mat_cell_fraction, rng, log, sprout_frac=0.12, waviness=3.0):
    H, W = canvas.shape
    mean_area = float(np.mean(stats["geometry"]["area"]))
    mat_area = mat_cell_fraction * n_target * mean_area / 0.92 * (H * W) / ((H - 2 * MARGIN) * (W - 2 * MARGIN))
    mat_fraction = min(0.6, mat_area / (H * W))

    # colony regions: elongated blobs of a very smooth field
    aniso = rng.uniform(1.4, 2.0)
    field = smooth_field((H, W), 230.0, rng, anisotropy=aniso if rng.random() < 0.5 else 1 / aniso)
    field += 0.35 * smooth_field((H, W), 90.0, rng) + 0.22 * smooth_field((H, W), 35.0, rng)
    mat = field > np.quantile(field, 1.0 - mat_fraction)
    mat = ndi.binary_opening(mat, iterations=10)
    mat = ndi.binary_closing(mat, iterations=4)
    mat_dil = ndi.binary_dilation(mat, iterations=18)
    director = Director((H, W), 38.0, rng)
    dens_field = smooth_field((H, W), 190.0, rng)
    density = np.exp(0.9 * dens_field)
    density[mat_dil] = 0.0
    density[:MARGIN // 2] = density[-MARGIN // 2:] = 0.0
    density[:, :MARGIN // 2] = density[:, -MARGIN // 2:] = 0.0
    cdf = np.cumsum(density.ravel()); cdf /= cdf[-1]

    def count_visible():
        return sum(1 for c in canvas.cells if crosses_image(c.pts, canvas.shape))

    # ---- mats: evenly spaced lanes of the director field, cut into cells ---------------------------
    t0 = time.time()
    lanes = build_lanes(mat, director, shapes, rng, waviness=waviness, log=log)
    mat_cells: list[Cell] = place_lane_cells(canvas, lanes, shapes, rng)
    log(f"lane cells: {len(mat_cells)} in {time.time() - t0:.1f}s, mat occupancy {(canvas.labels > 0)[mat].mean():.3f}")
    mat_yx = np.argwhere(mat)
    fails, attempts = 0, 0
    t0 = time.time()
    n_mat_target = int(mat_cell_fraction * n_target)
    hole_yx, hole_parent, since_holes = None, None, 10 ** 9
    K = 25  # placements tried per sampled shape (retrying positions avoids biasing towards short cells)

    mat_sl = ndi.find_objects(mat.astype(np.uint8))[0] if mat.any() else None

    def refresh_holes():
        if mat_sl is None:
            return np.zeros((0, 2), dtype=int), None
        occ = canvas.labels[mat_sl] > 0
        edt, (iy, ix) = ndi.distance_transform_edt(~occ, return_indices=True)
        cand = mat[mat_sl] & ~occ & (edt > 6.0)
        yx = np.argwhere(cand)
        if len(yx) == 0:
            return yx, None
        par = canvas.labels[mat_sl][iy[cand], ix[cand]]
        return yx + [mat_sl[0].start, mat_sl[1].start], par

    def sample_gap():
        return 0.0 if rng.random() < 0.5 else rng.uniform(0.0, 1.0)

    def beside(parent, shape, gap, s0=None, toward=None):
        """Offset child of parent; side chosen towards a point or at random."""
        if toward is not None:
            s0 = int(np.argmin(((parent.pts - toward) ** 2).sum(1)))
            th = headings(parent.pts)[s0]
            normal = np.array([-math.cos(th), math.sin(th)])
            side = 1.0 if np.dot(toward - parent.pts[s0], normal) > 0 else -1.0
        else:
            side = rng.choice([-1.0, 1.0])
        return offset_child(parent.pts, side * (parent.radius + shape["radius"] + gap - 0.8), shape["length"], rng, s0=s0)

    while len(mat_yx) and fails < 80 and attempts < 80000:
        shape = shapes.sample("mat")
        placed = None
        for _ in range(8):
            attempts += 1
            gap = sample_gap()
            u = rng.random()
            if mat_cells and u < 0.6:
                if since_holes > 40 or hole_yx is None:
                    hole_yx, hole_parent = refresh_holes()
                    since_holes = 0
                since_holes += 1
                if len(hole_yx) == 0:
                    continue
                k = rng.integers(len(hole_yx))
                pts = beside(canvas.cells[hole_parent[k] - 1], shape, gap, toward=hole_yx[k].astype(float))
                if pts is None:
                    continue
            elif mat_cells and u < 0.92:
                pts = beside(mat_cells[rng.integers(len(mat_cells))], shape, gap)
                if pts is None:
                    continue
            elif mat_cells and u < 0.96:
                parent = mat_cells[rng.integers(len(mat_cells))]
                s0 = rng.integers(len(parent.pts))
                th = headings(parent.pts)[s0]
                delta = rng.choice([-1.0, 1.0]) * (parent.radius + shape["radius"] + gap + 0.15)
                start = parent.pts[s0] + delta * np.array([-math.cos(th), math.sin(th)])
                pts = streamline(director, start, th, shape["length"], rng)
            else:
                start = mat_yx[rng.integers(len(mat_yx))].astype(float)
                pts = streamline(director, start, director.angle(*start), shape["length"], rng)
            if inside_fraction(pts, mat_dil) < 0.5:
                continue
            placed = canvas.try_place(pts, shape, "mat", gap=gap, keep_frac=0.75, min_len=60.0, tolerance=0.25)
            if placed is not None:
                break
        if placed is None:
            fails += 1
            continue
        fails = 0
        since_holes += 3
        mat_cells.append(placed)
    log(f"mats: {len(mat_cells)} cells after hole filling ({attempts} attempts, {time.time() - t0:.1f}s), "
        f"mat area {mat.mean():.3f}, occupancy {(canvas.labels > 0)[mat].mean():.3f}")

    # ---- sprouts: individual cells branching out of the colony edges ----------------------------
    t0 = time.time()
    edge_dist = ndi.distance_transform_edt(mat)

    def near_edge(p):
        y, x = int(min(max(round(p[0]), 0), H - 1)), int(min(max(round(p[1]), 0), W - 1))
        return edge_dist[y, x] < 30

    edge_cells = [c for c in mat_cells if near_edge(c.pts[0]) or near_edge(c.pts[-1])]
    n_sprout, attempts = 0, 0
    target = int(sprout_frac * len(mat_cells))
    while edge_cells and n_sprout < target and attempts < 60 * max(target, 1):
        attempts += 1
        parent = edge_cells[rng.integers(len(edge_cells))]
        th_all = headings(parent.pts)
        end = 0 if (near_edge(parent.pts[0]) and (not near_edge(parent.pts[-1]) or rng.random() < 0.5)) else -1
        th = th_all[0] + math.pi if end == 0 else th_all[-1]
        shape = shapes.sample("bundle")
        gap = rng.uniform(0.0, 1.5)
        if rng.random() < 0.55:
            # continue from the parent's end at a small angle
            th = th + rng.normal(0, math.radians(22))
            direction = np.array([math.sin(th), math.cos(th)])
            start = parent.pts[end] + (parent.radius + shape["radius"] + gap) * direction
            n = max(4, int(round(shape["length"] / STEP)))
            kappa = np.clip(shape["kappa_mean"] + shape["kappa_std"] * smooth_noise_1d(n, 8.0, rng), -KAPPA_MAX, KAPPA_MAX)
            pts = integrate_heading(start, th, kappa, STEP)
        else:
            # lie alongside the parent's end but stick out beyond it
            side = rng.choice([-1.0, 1.0])
            s0 = 0.15 * len(parent.pts) if end == 0 else 0.85 * len(parent.pts)
            pts = offset_child(parent.pts, side * (parent.radius + shape["radius"] + gap - 0.5), shape["length"] * 1.2, rng, s0=s0)
            if pts is None:
                continue
        if inside_fraction(pts, mat) > 0.6 or not crosses_image(pts, canvas.shape):
            continue
        if canvas.try_place(pts, shape, "sprout", gap=min(gap, 0.8), trim=False, tolerance=0.05) is not None:
            n_sprout += 1
    log(f"sprouts: {n_sprout} cells branching out of colony edges ({attempts} attempts, {time.time() - t0:.1f}s)")

    # ---- sparse cells and bundles --------------------------------------------------------------
    t0 = time.time()
    attempts, fails = 0, 0
    n_visible = count_visible()
    while n_visible < n_target and attempts < 100000 and fails < 200:
        make_bundle = rng.random() < 0.7
        shape = shapes.sample("bundle" if make_bundle else "free")
        parent = None
        for _ in range(K):
            attempts += 1
            idx = int(np.searchsorted(cdf, rng.random()))
            start = np.array([idx // W, idx % W], dtype=float)
            pts = free_centerline(start, rng.uniform(0, 2 * math.pi), shape, rng)
            if not crosses_image(pts, canvas.shape):
                continue
            parent = canvas.try_place(pts, shape, "free", gap=sample_gap(), trim=False)
            if parent is not None:
                break
        if parent is None:
            fails += 1
            continue
        fails = 0
        n_visible += 1
        # bundle: stack parallel neighbours on one or both sides
        if make_bundle:
            n_children = min(int(rng.geometric(0.25)), 12)
            sides = [rng.choice([-1.0, 1.0])] if rng.random() < 0.7 else [-1.0, 1.0]
            for side in sides:
                last = parent
                for _ in range(n_children):
                    if n_visible >= n_target:
                        break
                    cs = shapes.sample("bundle")
                    cs["radius"] = max(4.0, last.radius * math.exp(rng.normal(0, 0.06)))
                    child = None
                    for _ in range(6):
                        gap = sample_gap()
                        cpts = offset_child(last.pts, side * (last.radius + cs["radius"] + gap - 0.8), cs["length"], rng)
                        if cpts is None:
                            break
                        child = canvas.try_place(cpts, cs, "bundle", gap=gap, keep_frac=0.75, tolerance=0.12)
                        if child is not None:
                            break
                    if child is None:
                        break
                    last = child
                    n_visible += crosses_image(cpts, canvas.shape)
    log(f"free/bundles: {len(canvas.cells) - len(mat_cells)} cells in {attempts} attempts, {time.time() - t0:.1f}s; "
        f"visible {count_visible()} of {len(canvas.cells)}")
    for kind in ("mat", "sprout", "free", "bundle"):
        cs = [c for c in canvas.cells if c.kind == kind and crosses_image(c.pts, canvas.shape)]
        if cs:
            L = np.array([STEP * (len(c.pts) - 1) for c in cs])
            T = np.array([np.linalg.norm(c.pts[-1] - c.pts[0]) / max(STEP * (len(c.pts) - 1), 1) for c in cs])
            log(f"  {kind:6s} n={len(cs):4d} length p10/50/90 {np.percentile(L, [10, 50, 90]).round(0)} "
                f"tortuosity p10/50 {np.percentile(T, [10, 50]).round(3)}")
    return mat


def clean_labels(labels: np.ndarray, min_area: int = 20) -> int:
    """Keep only the largest connected component of every label and drop tiny fragments.
    Returns the number of labels that were modified."""
    changed = 0
    for label, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        local = labels[sl] == label
        comp, n = ndi.label(local)
        if n > 1:
            sizes = np.bincount(comp.ravel())[1:]
            keep = int(np.argmax(sizes)) + 1
            labels[sl][local & (comp != keep)] = 0
            local = comp == keep
            changed += 1
        if local.sum() < min_area:
            labels[sl][local] = 0
            changed += 1
    return changed


def fill_seams(labels: np.ndarray, rho_sigma: float, rho_thr: float = 0.5, rounds: int = 2) -> None:
    """In dense regions the reference masks partition the foreground: neighbouring cells share a
    boundary. Assign background pixels that lie between two or more different cells (1 px seams
    and wedge tips) to the neighbouring cell with the most adjacent pixels."""
    H, W = labels.shape
    rho = ndi.gaussian_filter((labels > 0).astype(np.float32), rho_sigma)
    dense = rho > rho_thr
    for _ in range(rounds):
        shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
        neigh = np.stack([np.roll(np.roll(labels, dy, axis=0), dx, axis=1) for dy, dx in shifts], axis=-1)
        cand = (labels == 0) & dense & (neigh > 0).any(axis=-1)
        if not cand.any():
            break
        nb = np.sort(neigh[cand], axis=1)                     # (n, 8)
        distinct = (np.diff(nb, axis=1) != 0).sum(axis=1) + 1 - (nb[:, 0] == 0)   # distinct nonzero labels
        two = distinct >= 2
        # most frequent nonzero label among the neighbours
        best = np.zeros(len(nb), dtype=labels.dtype)
        for k in range(8):
            v = nb[:, k]
            cnt = (nb == v[:, None]).sum(axis=1)
            cur = (nb == best[:, None]).sum(axis=1)
            take = (v > 0) & (cnt > cur)
            best[take] = v[take]
        idx = np.flatnonzero(cand)
        sel = idx[two & (best > 0)]
        labels.reshape(-1)[sel] = best[two & (best > 0)]


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
def signed_distance(local_mask):
    return ndi.distance_transform_edt(~local_mask) - ndi.distance_transform_edt(local_mask)


def render(canvas, stats, rng, log, noise_scale=1.0, own_mask=False, occlusion=0.0, occlusion_halo_px=4,
           composite=False, halo_plateau_px=2.0, halo_fade_px=5.0, downscale=1, smooth_px=0.0) -> np.ndarray:
    """own_mask=True renders every cell from its full tube mask (cells may overlap in the image),
    otherwise from its pixels in the label image. `occlusion` applies where cells overlap: 0 adds
    both cells' profiles (a crossing is darker and the top cell is not visible), 1 removes the
    lower cell's contribution under the top cell so the top cell runs unbroken through the
    crossing and the lower cell is hidden under it, values between leave it faintly visible. Outside
    the top cell's tube the lower cell returns over `occlusion_halo_px` pixels, so the top cell's
    halo blends over it rather than cutting it. `composite=True` instead paints the cells one by
    one from the lowest z to the highest: inside its tube and out to `halo_plateau_px` beyond it a
    cell replaces whatever was painted before, and from there to `halo_fade_px` it blends in, so
    the top cell at a crossing is opaque, its bright rim runs across the lower cell, and the sum
    of halos further out is the additive one the profile was fitted to. `downscale` bins the
    rendered signal by that factor before the noise is added, so the output has coarser pixels,
    smaller cells in pixels, and noise with the measured per-pixel statistics."""
    H, W = canvas.shape
    it = stats["intensity"]
    d_min, d_max, d_bin = it["d_min"], it["d_max"], it["d_bin"]
    h2d = np.array(it["h2d"], dtype=np.float64)
    # bins the fit had no data for were left at exactly zero; interpolating through them draws a
    # light seam at the boundary and a dark ring a few pixels out around every cell, so fill them
    # from their neighbours along the distance axis
    for row in h2d:
        empty = row == 0.0
        empty[0] = empty[-1] = False
        if empty.any():
            idx = np.arange(len(row))
            row[empty] = np.interp(idx[empty], idx[~empty], row[~empty])
        # inside the cell the fit rebounds past its darkest point, up to a bright spike at the
        # deepest bin that only the widest cells reach, which drew a light stripe along the axis
        # of every wide cell: allow the core to lighten by at most a quarter of the body's depth
        k = int(np.argmin(row))
        row[:k] = np.minimum(row[:k], 0.75 * row[k])
        # the skirt ends at d_max with a step: taper it to zero over the last ten pixels
        taper = np.clip((len(row) - np.arange(len(row))) / (10.0 / d_bin), 0.0, 1.0)
        row *= taper
    rho_c = np.array(it["rho_centers"])
    n_bins = h2d.shape[1]
    offsets = np.array(it["cell_offsets"])
    offsets = offsets - offsets.mean()          # the fitted profile already carries the mean
    axial_std = 1.6 * it["axial"]["axial_std_quantiles"][1]   # measured after 3 px smoothing
    axial_sigma = 5.0
    total = np.zeros((H, W), dtype=np.float32)
    fg = canvas.labels > 0
    rho = ndi.gaussian_filter(fg.astype(np.float32), it["rho_sigma"])
    t0 = time.time()
    order = sorted(canvas.cells, key=lambda c: c.z) if composite else canvas.cells
    for cell in order:
        r_max = float(cell.r_profile.max())
        td = tube_distance(cell.pts, r_max, PAD, canvas.shape)
        if td is None:
            continue
        r0, c0, dist, arc = td
        if own_mask:
            local = dist < cell.radius_at(arc)
        else:
            local = canvas.labels[r0:r0 + dist.shape[0], c0:c0 + dist.shape[1]] == cell.label
        if not local.any():
            continue
        d = signed_distance(local)
        rho_l = rho[r0:r0 + dist.shape[0], c0:c0 + dist.shape[1]]
        ri = np.clip((rho_l - rho_c[0]) / (rho_c[1] - rho_c[0]), 0, len(rho_c) - 1)
        di = np.clip((d - d_min) / d_bin - 0.5, 0, n_bins - 1)
        contrib = ndi.map_coordinates(h2d, [ri.ravel(), di.ravel()], order=1, mode="nearest").reshape(d.shape)
        contrib = np.where((d >= d_min) & (d < d_max), contrib, 0.0)
        # per-cell brightness offset and axial variation, faded out towards the boundary
        w = np.clip(-d / 3.0, 0.0, 1.0)
        n_arc = len(cell.pts)
        axial = axial_std * smooth_noise_1d(n_arc, axial_sigma, rng)
        s = np.clip(arc / STEP, 0, n_arc - 1).astype(int)
        offset = float(rng.choice(offsets)) * math.exp(rng.normal(0, 0.1))
        contrib += w * (offset + axial[s])
        if composite:
            alpha = np.where(d < 0, 1.0, np.clip((halo_fade_px - d) / max(halo_fade_px - halo_plateau_px, 1e-6), 0.0, 1.0))
            alpha = np.where(d < halo_plateau_px, 1.0, alpha).astype(np.float32)
            sl_ = (slice(r0, r0 + dist.shape[0]), slice(c0, c0 + dist.shape[1]))
            total[sl_] = total[sl_] * (1.0 - alpha) + contrib.astype(np.float32)
            continue
        under = getattr(canvas, "under", None)
        if occlusion > 0 and under is not None:
            # the pixels of this cell that lie under another cell, widened by the halo band so the
            # top cell's bright rim runs unbroken across this cell's body
            occluded = under[r0:r0 + dist.shape[0], c0:c0 + dist.shape[1]] == cell.label
            if occluded.any():
                # opaque inside the top cell's tube, then the top cell's halo blends over this cell
                # with a weight that ramps down to zero over the halo band
                if int(occlusion_halo_px) > 0:
                    ramp = np.clip(1.0 - ndi.distance_transform_edt(~occluded) / float(occlusion_halo_px), 0.0, 1.0)
                else:
                    ramp = occluded.astype(np.float64)
                weight = ndi.gaussian_filter(ramp.astype(np.float32), 0.7) * local
                contrib = contrib * (1.0 - occlusion * weight)
        total[r0:r0 + dist.shape[0], c0:c0 + dist.shape[1]] += contrib.astype(np.float32)
    log(f"render: cell profiles {time.time() - t0:.1f}s")
    if smooth_px > 0:
        # optical softening of the whole signal, before the haze, the noise and any binning
        total = ndi.gaussian_filter(total, smooth_px)
    fgf = fg.astype(np.float32)
    for sigma, coef in zip(it["haze_sigmas"], it["haze_coef"]):
        total += np.float32(coef) * ndi.gaussian_filter(fgf, sigma)
    # monotone correction of the additive sum
    gx, gy = np.array(it["g_x"]), np.maximum.accumulate(np.array(it["g_y"]))
    total = np.interp(total, gx, gy).astype(np.float32)  # clamps outside the fitted range (0.1%..99.9%)

    # illumination field: a medium-scale field plus a large-scale gradient
    bg = stats["background"]
    B = bg["mean"] + bg["std"] * (math.sqrt(0.6) * smooth_field((H, W), 120.0, rng)
                                  + math.sqrt(0.4) * smooth_field((H, W), 600.0, rng))
    if downscale > 1:
        k = int(downscale)
        Hs, Ws = H // k, W // k
        total = total[:Hs * k, :Ws * k].reshape(Hs, k, Ws, k).mean(axis=(1, 3)).astype(np.float32)
        B = B[:Hs * k, :Ws * k].reshape(Hs, k, Ws, k).mean(axis=(1, 3))
        fgf = fgf[:Hs * k, :Ws * k].reshape(Hs, k, Ws, k).mean(axis=(1, 3))
        H, W = Hs, Ws
    # spatially correlated noise mixture
    noise = np.zeros((H, W), dtype=np.float32)
    for comp in stats["noise"]["mixture_far"]["components"]:
        wn = rng.standard_normal((H, W)).astype(np.float32)
        if comp["sigma"] > 0:
            wn = ndi.gaussian_filter(wn, comp["sigma"])
            wn /= wn.std() + 1e-9
        noise += np.float32(comp["std"] * noise_scale) * wn
    extra_in = 0.8 * noise_scale * math.sqrt(max(stats["noise"]["highpass_std_inside"] ** 2 - stats["noise"]["highpass_std_far"] ** 2, 0.0))
    noise += (fgf * np.float32(extra_in)) * rng.standard_normal((H, W)).astype(np.float32)

    img = B.astype(np.float32) + total + noise
    # debris: a few dark specks and rarely a bright dirt blob
    n_specks = rng.poisson(14 * H * W / 4.15e6)
    for _ in range(n_specks):
        y, x = rng.integers(0, H), rng.integers(0, W)
        s = rng.uniform(1.2, 2.6)
        depth = rng.uniform(1500, 7000)
        yy, xx = np.mgrid[max(y - 12, 0):min(y + 13, H), max(x - 12, 0):min(x + 13, W)]
        img[yy, xx] -= depth * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s * s))
    if rng.random() < 0.5:
        y, x = rng.integers(MARGIN, H - MARGIN), rng.integers(MARGIN, W - MARGIN)
        blob = smooth_field((61, 61), 4.0, rng)
        yy, xx = np.mgrid[-30:31, -30:31]
        env = np.exp(-(yy ** 2 + xx ** 2) / (2 * 9.0 ** 2))
        img[y - 30:y + 31, x - 30:x + 31] += (9000 * env * (0.6 + 0.8 * blob)).astype(np.float32)
    return np.clip(img, 0, 65535)


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", default=os.path.join(os.path.dirname(__file__), "stats_real.json"))
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--shape", type=int, nargs=2, default=[2056, 2056], metavar=("H", "W"))
    ap.add_argument("--n-cells", type=int, default=1024, help="target number of cells visible in the image")
    ap.add_argument("--mat-cell-fraction", type=float, default=0.45, help="share of cells packed in dense mats")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiplies every noise component (1 = as measured)")
    ap.add_argument("--sprout-frac", type=float, default=0.12, help="cells branching out of colony edges, as a share of mat cells")
    ap.add_argument("--waviness", type=float, default=3.0, help="lane waviness amplitude in px (mat cell bending)")
    ap.add_argument("--length-scale", type=float, default=1.0, help="multiplies the bootstrapped cell lengths (1 = as measured)")
    ap.add_argument("--width-scale", type=float, default=1.0, help="multiplies the bootstrapped cell widths (1 = as measured)")
    ap.add_argument("--composite", action="store_true", help="paint cells in height order: opaque inside the tube and across the halo peak, blended beyond")
    ap.add_argument("--halo-plateau-px", type=float, default=2.0)
    ap.add_argument("--halo-fade-px", type=float, default=5.0)
    ap.add_argument("--downscale", type=int, default=1, help="render at the fitted pixel scale, then bin the image by this factor: --shape is the output size")
    ap.add_argument("--smooth-px", type=float, default=0.0, help="Gaussian sigma applied to the rendered signal before noise and binning")
    ap.add_argument("--preview", action="store_true", help="also write PNG previews")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    stats = json.load(open(args.stats))
    os.makedirs(args.out, exist_ok=True)
    log = lambda s: print(s, flush=True)

    H, W = args.shape[0] * args.downscale, args.shape[1] * args.downscale
    canvas = Canvas((H + 2 * MARGIN, W + 2 * MARGIN), rng)
    shapes = Shapes(stats, rng, args.length_scale, args.width_scale)
    mat = layout(canvas, shapes, stats, args.n_cells, args.mat_cell_fraction, rng, log,
                 sprout_frac=args.sprout_frac, waviness=args.waviness)
    occ0 = (canvas.labels > 0).mean()
    fill_seams(canvas.labels, stats["intensity"]["rho_sigma"])
    log(f"seam fill: foreground {occ0:.3f} -> {(canvas.labels > 0).mean():.3f}; "
        f"label cleanup touched {clean_labels(canvas.labels)} labels")
    for i, c in enumerate(canvas.cells):
        c.z = float(i)            # no overlaps here; the order only decides whose halo wins inside a neighbour
    img = render(canvas, stats, rng, log, noise_scale=args.noise_scale, composite=args.composite,
                 halo_plateau_px=args.halo_plateau_px, halo_fade_px=args.halo_fade_px, downscale=args.downscale, smooth_px=args.smooth_px)

    sl = (slice(MARGIN, MARGIN + H), slice(MARGIN, MARGIN + W))
    k = args.downscale
    if k > 1:
        m = MARGIN // k
        image = np.round(img[m:m + H // k, m:m + W // k]).astype(np.uint16)
        labels = canvas.labels[sl][k // 2::k, k // 2::k]
        H, W = H // k, W // k
    else:
        image = np.round(img[sl]).astype(np.uint16)
        labels = canvas.labels[sl]
    # keep only cells with pixels in the image, relabel consecutively
    keep = np.unique(labels[labels > 0])
    lut = np.zeros(labels.max() + 1, dtype=np.int64)
    lut[keep] = np.arange(1, len(keep) + 1)
    mask = lut[labels].astype(np.uint16)
    tifffile.imwrite(os.path.join(args.out, "image.tif"), image, description=json.dumps({"shape": [H, W]}))
    tifffile.imwrite(os.path.join(args.out, "mask.tif"), mask)
    meta = {"seed": args.seed, "shape": [H, W], "n_cells": int(mask.max()), "fg_fraction": float((mask > 0).mean()),
            "mat_cell_fraction": args.mat_cell_fraction, "noise_scale": args.noise_scale, "sprout_frac": args.sprout_frac,
            "waviness": args.waviness, "length_scale": args.length_scale, "width_scale": args.width_scale,
            "composite": args.composite, "halo_plateau_px": args.halo_plateau_px, "halo_fade_px": args.halo_fade_px, "downscale": args.downscale, "smooth_px": args.smooth_px,
            "stats": os.path.abspath(args.stats),
            "kinds": {k: int(sum(1 for c in canvas.cells if c.kind == k and lut[c.label] > 0)) for k in ("mat", "sprout", "free", "bundle")},
            "image_quantiles": {str(p): float(np.quantile(image, p)) for p in (0.001, 0.01, 0.5, 0.99, 0.999)}}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    log(f"wrote {args.out}: {meta['n_cells']} cells, foreground {meta['fg_fraction']:.3f}, kinds {meta['kinds']}")

    if args.preview:
        from skimage import color, io, segmentation, transform
        lo, hi = np.percentile(image, [0.5, 99.5])
        g = np.clip((image.astype(float) - lo) / (hi - lo), 0, 1)
        io.imsave(os.path.join(args.out, "preview_image.png"), (transform.resize(g, (H // 2, W // 2)) * 255).astype(np.uint8))
        ov = color.label2rgb(mask, image=g, alpha=0.35, bg_label=0)
        ov = segmentation.mark_boundaries(ov, mask, color=(1, 1, 0), mode="inner")
        io.imsave(os.path.join(args.out, "preview_overlay.png"), (transform.resize(ov, (H // 2, W // 2, 3)) * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
