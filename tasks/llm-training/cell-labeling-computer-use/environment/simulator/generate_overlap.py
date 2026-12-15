#!/usr/bin/env python3
"""Loose layouts of longer cells that cross and overlap each other, with exact per-cell masks.

Same measured statistics and rendering as generate.py, but no dense colonies: cells are scattered
with a smooth density field (some form parallel bundles), are on average longer (--length-scale),
and are allowed to cross other cells (--cross-prob, --max-overlap). Crossing cells are stacked in a
random z-order; the image renders every cell from its full tube, so crossings appear darker.

Outputs
  image.tif        uint16 phase-contrast image
  mask.tif         top-most label per pixel (occluded parts of lower cells are missing here)
  mask_under.tif   second layer: the occluded cell's label where two cells overlap (0 elsewhere)
  instances.npz    exact full masks of every cell: label, bbox (r0, c0, h, w) and packed bits;
                   load with `load_instances()` from this file
  meta.json        parameters and counts

Usage: generate_overlap.py --out out/overlap_0 --shape 2056 2056 --n-cells 1024 --length-scale 1.3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as G  # noqa: E402

STEP = G.STEP


class OverlapCanvas:
    """Label canvas where cells may overlap. `labels` holds the top-most cell per pixel, `under`
    the occluded cell (second layer). Every cell's full mask is kept for the exact instances."""

    def __init__(self, shape, rng):
        self.shape = shape
        self.labels = np.zeros(shape, dtype=np.int32)
        self.under = np.zeros(shape, dtype=np.int32)
        self.z = np.full(shape, -np.inf)          # height of the top cell at each pixel
        self.cells: list[G.Cell] = []
        self.masks: list[tuple[int, int, np.ndarray]] = []
        self.rng = rng

    def place(self, pts, shape, kind, max_overlap=0.0, on_top=None) -> G.Cell | None:
        r = shape["radius"]
        n = len(pts)
        arc0 = np.arange(n) * STEP
        end_dist = np.minimum(arc0, arc0[-1] - arc0)
        taper = np.minimum(1.0, 0.93 + 0.07 * end_dist / (1.0 * r))
        r_profile = r * taper * (1.0 + 0.01 * G.smooth_noise_1d(n, 12.0, self.rng))
        cell = G.Cell(pts, r, r_profile, kind)
        td = G.tube_distance(pts, r * 1.1, 2, self.shape)
        if td is None:
            return None
        r0, c0, dist, arc = td
        mask = dist < cell.radius_at(arc)
        if mask.sum() < 20:
            return None
        view = self.labels[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
        under = self.under[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
        overlap = float((view[mask] > 0).mean())
        if overlap > max_overlap:
            return None
        # no more than two cells on any pixel
        if overlap > 0 and (under[mask] > 0).any():
            return None
        cell.label = len(self.cells) + 1
        # every cell has a height; where two overlap the higher one is on top, so the order is
        # the same at every crossing and the image can be painted in that order
        cell.z = float(self.rng.random()) if on_top is None else (2.0 if on_top else -1.0)
        zview = self.z[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
        above = mask & (view > 0) & (zview < cell.z)      # this cell lies on top of what is there
        below = mask & (view > 0) & ~above
        under[above] = view[above]
        view[above] = cell.label
        zview[above] = cell.z
        free = mask & (view == 0)
        view[free] = cell.label
        zview[free] = cell.z
        under[below] = cell.label
        self.cells.append(cell)
        self.masks.append((r0, c0, mask))
        return cell


def layout(canvas: OverlapCanvas, shapes: G.Shapes, n_target, rng, log, length_scale, cross_prob,
           max_overlap, bundle_prob):
    H, W = canvas.shape
    dens_field = G.smooth_field((H, W), 190.0, rng)
    density = np.exp(0.9 * dens_field)
    density[:G.MARGIN // 2] = density[-G.MARGIN // 2:] = 0.0
    density[:, :G.MARGIN // 2] = density[:, -G.MARGIN // 2:] = 0.0
    cdf = np.cumsum(density.ravel()); cdf /= cdf[-1]

    def sample(context):
        sh = shapes.sample(context)
        sh["length"] *= length_scale
        return sh

    def visible():
        return sum(1 for c in canvas.cells if G.crosses_image(c.pts, canvas.shape))

    t0 = time.time()
    n_visible, attempts, fails, n_cross = 0, 0, 0, 0
    while n_visible < n_target and attempts < 200000 and fails < 300:
        make_bundle = rng.random() < bundle_prob
        shape = sample("bundle" if make_bundle else "free")
        cross = rng.random() < cross_prob
        parent = None
        for _ in range(25):
            attempts += 1
            idx = int(np.searchsorted(cdf, rng.random()))
            start = np.array([idx // W, idx % W], dtype=float)
            pts = G.free_centerline(start, rng.uniform(0, 2 * math.pi), shape, rng)
            if not G.crosses_image(pts, canvas.shape):
                continue
            parent = canvas.place(pts, shape, "free", max_overlap=max_overlap if cross else 0.0)
            if parent is not None:
                break
        if parent is None:
            fails += 1
            continue
        fails = 0
        n_visible += 1
        n_cross += int(cross)
        if make_bundle:
            n_children = min(int(rng.geometric(0.3)), 10)
            sides = [rng.choice([-1.0, 1.0])] if rng.random() < 0.7 else [-1.0, 1.0]
            for side in sides:
                last = parent
                for _ in range(n_children):
                    if n_visible >= n_target:
                        break
                    cs = sample("bundle")
                    cs["radius"] = max(4.0, last.radius * math.exp(rng.normal(0, 0.06)))
                    child = None
                    for _ in range(6):
                        gap = 0.0 if rng.random() < 0.5 else rng.uniform(0.0, 1.0)
                        cpts = G.offset_child(last.pts, side * (last.radius + cs["radius"] + gap - 0.8), cs["length"], rng)
                        if cpts is None:
                            break
                        # bundle members touch their neighbour (tiny overlap) but do not cross others
                        child = canvas.place(cpts, cs, "bundle", max_overlap=0.08)
                        if child is not None:
                            break
                    if child is None:
                        break
                    last = child
                    n_visible += G.crosses_image(cpts, canvas.shape)
    n_over = int(((canvas.under > 0)).sum())
    log(f"layout: {len(canvas.cells)} cells ({visible()} visible) in {attempts} attempts, {time.time() - t0:.1f}s; "
        f"{n_over} px covered twice")
    for kind in ("free", "bundle"):
        cs = [c for c in canvas.cells if c.kind == kind and G.crosses_image(c.pts, canvas.shape)]
        if cs:
            L = np.array([STEP * (len(c.pts) - 1) for c in cs])
            log(f"  {kind:6s} n={len(cs):4d} length p10/50/90 {np.percentile(L, [10, 50, 90]).round(0)}")


def save_instances(path, canvas: OverlapCanvas, sl, lut, k: int = 1):
    """Exact full masks of the cells visible in the cropped image (packed bits). With a downscale
    factor k the masks are sampled at the output pixels' centres, like the label images."""
    labels, r0s, c0s, hs, ws, bits, offsets = [], [], [], [], [], [], [0]
    for cell, (r0, c0, m) in zip(canvas.cells, canvas.masks):
        new = int(lut[cell.label])
        if new == 0:
            continue
        # crop the mask to the image window
        rr0, cc0 = r0 - sl[0].start, c0 - sl[1].start
        Hc, Wc = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        y0, x0 = max(rr0, 0), max(cc0, 0)
        y1, x1 = min(rr0 + m.shape[0], Hc), min(cc0 + m.shape[1], Wc)
        if y1 <= y0 or x1 <= x0:
            continue
        sub = m[y0 - rr0:y1 - rr0, x0 - cc0:x1 - cc0]
        if k > 1:
            i0, i1 = -((k // 2 - y0) // k), (y1 - 1 - k // 2) // k + 1   # output rows whose centre k*i + k//2 lies in [y0, y1)
            j0, j1 = -((k // 2 - x0) // k), (x1 - 1 - k // 2) // k + 1
            if i1 <= i0 or j1 <= j0:
                continue
            ii = np.arange(i0, i1) * k + k // 2 - y0; jj = np.arange(j0, j1) * k + k // 2 - x0
            sub = sub[np.ix_(ii, jj)]; y0, x0 = i0, j0
        if not sub.any():
            continue
        labels.append(new); r0s.append(y0); c0s.append(x0); hs.append(sub.shape[0]); ws.append(sub.shape[1])
        packed = np.packbits(sub.ravel())
        bits.append(packed); offsets.append(offsets[-1] + len(packed))
    np.savez_compressed(path, label=np.array(labels), r0=np.array(r0s), c0=np.array(c0s), h=np.array(hs), w=np.array(ws),
                        bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8), offsets=np.array(offsets))
    return len(labels)


def load_instances(path):
    """Returns a list of (label, r0, c0, mask) with full (possibly overlapping) boolean masks."""
    z = np.load(path)
    out = []
    for i in range(len(z["label"])):
        h, w = int(z["h"][i]), int(z["w"][i])
        packed = z["bits"][int(z["offsets"][i]):int(z["offsets"][i + 1])]
        m = np.unpackbits(packed)[:h * w].reshape(h, w).astype(bool)
        out.append((int(z["label"][i]), int(z["r0"][i]), int(z["c0"][i]), m))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", default=os.path.join(os.path.dirname(__file__), "stats_real.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", type=int, nargs=2, default=[2056, 2056], metavar=("H", "W"))
    ap.add_argument("--n-cells", type=int, default=1024)
    ap.add_argument("--length-scale", type=float, default=1.3, help="multiplies the bootstrapped cell lengths")
    ap.add_argument("--cross-prob", type=float, default=0.6, help="share of cells that are allowed to cross others")
    ap.add_argument("--max-overlap", type=float, default=0.35, help="max share of a crossing cell's area that may overlap")
    ap.add_argument("--bundle-prob", type=float, default=0.4, help="share of cells that start a parallel bundle")
    ap.add_argument("--width-scale", type=float, default=1.0, help="multiplies the bootstrapped cell widths (1 = as measured)")
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--occlusion", type=float, default=0.0, help="0 = additive crossings (top cell not visible); 1 = the lower cell is cut under the top cell")
    ap.add_argument("--occlusion-halo-px", type=int, default=4, help="how far beyond the top cell's tube the cut extends, so its halo crosses the lower cell")
    ap.add_argument("--composite", action="store_true", help="paint cells in height order: opaque inside the tube and across the halo peak, blended beyond")
    ap.add_argument("--halo-plateau-px", type=float, default=2.0)
    ap.add_argument("--halo-fade-px", type=float, default=5.0)
    ap.add_argument("--downscale", type=int, default=1, help="render at the fitted pixel scale, then bin the image by this factor: --shape is the output size")
    ap.add_argument("--smooth-px", type=float, default=0.0, help="Gaussian sigma applied to the rendered signal before noise and binning")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    stats = json.load(open(args.stats))
    os.makedirs(args.out, exist_ok=True)
    log = lambda s: print(s, flush=True)
    H, W = args.shape[0] * args.downscale, args.shape[1] * args.downscale
    canvas = OverlapCanvas((H + 2 * G.MARGIN, W + 2 * G.MARGIN), rng)
    shapes = G.Shapes(stats, rng, 1.0, args.width_scale)
    layout(canvas, shapes, args.n_cells, rng, log, args.length_scale, args.cross_prob, args.max_overlap, args.bundle_prob)
    img = G.render(canvas, stats, rng, log, noise_scale=args.noise_scale, own_mask=True, occlusion=args.occlusion, occlusion_halo_px=args.occlusion_halo_px,
                   composite=args.composite, halo_plateau_px=args.halo_plateau_px, halo_fade_px=args.halo_fade_px, downscale=args.downscale, smooth_px=args.smooth_px)

    sl = (slice(G.MARGIN, G.MARGIN + H), slice(G.MARGIN, G.MARGIN + W))
    k = args.downscale
    if k > 1:
        # the rendered image is already binned; the margin and the masks are binned here, the
        # masks by the label at each output pixel's centre
        m = G.MARGIN // k
        image = np.round(img[m:m + H // k, m:m + W // k]).astype(np.uint16)
        top = canvas.labels[sl][k // 2::k, k // 2::k]; under = canvas.under[sl][k // 2::k, k // 2::k]
        H, W = H // k, W // k
    else:
        image = np.round(img[sl]).astype(np.uint16)
        top, under = canvas.labels[sl], canvas.under[sl]
    keep = np.unique(np.concatenate([top[top > 0], under[under > 0]]))
    lut = np.zeros(max(int(top.max()), int(under.max())) + 1, dtype=np.int64)
    lut[keep] = np.arange(1, len(keep) + 1)
    mask_top, mask_under = lut[top].astype(np.uint16), lut[under].astype(np.uint16)
    tifffile.imwrite(os.path.join(args.out, "image.tif"), image, description=json.dumps({"shape": [H, W]}))
    tifffile.imwrite(os.path.join(args.out, "mask.tif"), mask_top)
    tifffile.imwrite(os.path.join(args.out, "mask_under.tif"), mask_under)
    n_inst = save_instances(os.path.join(args.out, "instances.npz"), canvas, sl, lut, k)
    # cells hidden completely by others in the top mask
    hidden = int(len(keep) - len(np.unique(mask_top[mask_top > 0])))
    meta = {"seed": args.seed, "shape": [H, W], "n_cells": int(len(keep)), "n_instances_saved": n_inst,
            "cells_fully_hidden_in_top_mask": hidden, "fg_fraction": float((mask_top > 0).mean()),
            "overlap_px": int((mask_under > 0).sum()), "length_scale": args.length_scale, "cross_prob": args.cross_prob,
            "max_overlap": args.max_overlap, "bundle_prob": args.bundle_prob, "width_scale": args.width_scale, "noise_scale": args.noise_scale, "occlusion": args.occlusion, "occlusion_halo_px": args.occlusion_halo_px,
            "composite": args.composite, "halo_plateau_px": args.halo_plateau_px, "halo_fade_px": args.halo_fade_px, "downscale": args.downscale, "smooth_px": args.smooth_px}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    log(f"wrote {args.out}: {meta['n_cells']} cells, foreground {meta['fg_fraction']:.3f}, "
        f"{meta['overlap_px']} px overlapped, {hidden} cells fully hidden in the top mask")

    if args.preview:
        from skimage import io, segmentation, transform
        lo, hi = np.percentile(image, [0.5, 99.5])
        g = np.clip((image.astype(float) - lo) / (hi - lo), 0, 1)
        io.imsave(os.path.join(args.out, "preview_image.png"), (transform.resize(g, (H // 2, W // 2)) * 255).astype(np.uint8))
        ov = np.dstack([g] * 3)
        for label, r0, c0, m in load_instances(os.path.join(args.out, "instances.npz")):
            edge = m & ~ndi.binary_erosion(m)
            ov[r0:r0 + m.shape[0], c0:c0 + m.shape[1]][edge] = (1.0, 1.0, 0.0)
        io.imsave(os.path.join(args.out, "preview_instances.png"), (transform.resize(ov, (H // 2, W // 2, 3)) * 255).astype(np.uint8))
        ov2 = segmentation.mark_boundaries(np.dstack([g] * 3), mask_top, color=(1, 1, 0), mode="inner")
        io.imsave(os.path.join(args.out, "preview_topmask.png"), (transform.resize(ov2, (H // 2, W // 2, 3)) * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
