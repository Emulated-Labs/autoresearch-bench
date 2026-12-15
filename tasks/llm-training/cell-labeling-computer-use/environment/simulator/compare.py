#!/usr/bin/env python3
"""Compare a synthetic image+mask against the real one: side-by-side full-resolution crops
(densest and a sparse region of each) and a table of the measured statistics.

Usage: compare.py <real_stats.json> <synth_stats.json> <real_image> <real_mask> <synth_image> <synth_mask> <out.png>
"""
import json
import sys

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import io, segmentation


def q(v, p):
    return float(np.quantile(v, p))


def table(a, b):
    rows = []
    for k in ("length", "radius", "kappa_mean", "kappa_std", "tortuosity", "area"):
        va, vb = np.array(a["geometry"][k]), np.array(b["geometry"][k])
        if k == "kappa_mean":
            va, vb = np.abs(va), np.abs(vb)
        for p in (0.1, 0.5, 0.9):
            rows.append((f"{k} p{int(p*100)}", q(va, p), q(vb, p)))
    rows.append(("n_cells", a["n_cells"], b["n_cells"]))
    rows.append(("fg_fraction", a["fg_fraction"], b["fg_fraction"]))
    rows.append(("border_fraction", a["geometry"]["border_fraction"], b["geometry"]["border_fraction"]))
    rows.append(("contact px / cell", a["layout"]["contact_per_cell"], b["layout"]["contact_per_cell"]))
    rows.append(("n_clusters", a["layout"]["n_clusters"], b["layout"]["n_clusters"]))
    rows.append(("largest cluster", a["layout"]["largest_cluster_cells"], b["layout"]["largest_cluster_cells"]))
    for i, (x, y) in enumerate(zip(a["layout"]["tile_occupancy_hist"], b["layout"]["tile_occupancy_hist"])):
        rows.append((f"tiles occ {i/10:.1f}-{(i+1)/10:.1f}", x, y))
    for k in ("0.01", "0.5", "0.99"):
        rows.append((f"image q{k}", a["intensity"]["image_quantiles"][k], b["intensity"]["image_quantiles"][k]))
    rows.append(("background mean", a["background"]["mean"], b["background"]["mean"]))
    rows.append(("background std", a["background"]["std"], b["background"]["std"]))
    rows.append(("noise far std", a["noise"]["far_std"], b["noise"]["far_std"]))
    rows.append(("noise inside std", a["noise"]["inside_std"], b["noise"]["inside_std"]))
    rows.append(("highpass far", a["noise"]["highpass_std_far"], b["noise"]["highpass_std_far"]))
    rows.append(("highpass inside", a["noise"]["highpass_std_inside"], b["noise"]["highpass_std_inside"]))
    rows.append(("autocorr lag1", a["noise"]["autocorr_far"]["1"], b["noise"]["autocorr_far"]["1"]))
    rows.append(("autocorr lag8", a["noise"]["autocorr_far"]["8"], b["noise"]["autocorr_far"]["8"]))
    rows.append(("autocorr lag32", a["noise"]["autocorr_far"]["32"], b["noise"]["autocorr_far"]["32"]))
    rows.append(("body depth", a["intensity"]["body_depth"], b["intensity"]["body_depth"]))
    rows.append(("axial std p50", a["intensity"]["axial"]["axial_std_quantiles"][1], b["intensity"]["axial"]["axial_std_quantiles"][1]))
    rows.append(("cell offset std", a["intensity"]["cell_mean_offset_std"], b["intensity"]["cell_mean_offset_std"]))
    d_min, d_bin = a["intensity"]["d_min"], a["intensity"]["d_bin"]
    for d in (-8, -5, -3, -1, 1, 2, 3, 5, 8, 12, 18):
        i = int((d - d_min) / d_bin)
        rows.append((f"image mean at d={d:+d}", a["intensity"]["image_mean_by_bin"][i], b["intensity"]["image_mean_by_bin"][i]))
    for ctx in ("dense", "isolated"):
        for d in (-5, -3, -1, 1, 3, 6):
            i = int((d - d_min) / d_bin)
            rows.append((f"{ctx[:4]} image at d={d:+d}", a["intensity"]["image_mean_by_bin_ctx"][ctx][i], b["intensity"]["image_mean_by_bin_ctx"][ctx][i]))
        for j, p in enumerate((10, 50, 90)):
            rows.append((f"{ctx[:4]} radius p{p}", a["geometry"]["radius_by_context"][ctx][j], b["geometry"]["radius_by_context"][ctx][j]))
        rows.append((f"{ctx[:4]} length p50", a["geometry"]["length_by_context"][ctx][1], b["geometry"]["length_by_context"][ctx][1]))
        for j, p in enumerate((10, 50)):
            rows.append((f"{ctx[:4]} tortuosity p{p}", a["geometry"]["tortuosity_by_context"][ctx][j], b["geometry"]["tortuosity_by_context"][ctx][j]))
    print(f"{'stat':24s} {'real':>12s} {'synth':>12s}")
    for name, x, y in rows:
        print(f"{name:24s} {x:12.4g} {y:12.4g}")


def crops(img, mask, size=420):
    fg = mask > 0
    d = ndi.uniform_filter(fg.astype(float), size)
    H, W = fg.shape
    def origin(y, x):
        return max(0, min(y - size // 2, H - size)), max(0, min(x - size // 2, W - size))
    dense = origin(*np.unravel_index(d.argmax(), d.shape))
    # sparse: occupancy closest to 0.2
    sparse = origin(*np.unravel_index(np.abs(d - 0.2).argmin(), d.shape))
    lo, hi = np.percentile(img, [0.5, 99.5])
    g = np.clip((img.astype(float) - lo) / (hi - lo), 0, 1)
    out = []
    for (y, x) in (dense, sparse):
        c = g[y:y + size, x:x + size]
        ov = segmentation.mark_boundaries(np.dstack([c] * 3), mask[y:y + size, x:x + size], color=(1, 1, 0), mode="inner")
        out.append(np.concatenate([np.dstack([c] * 3), ov], axis=0))
    return np.concatenate(out, axis=1)


def main(real_stats, synth_stats, real_img, real_mask, synth_img, synth_mask, out_png):
    a, b = json.load(open(real_stats)), json.load(open(synth_stats))
    table(a, b)
    ra = crops(tifffile.imread(real_img), tifffile.imread(real_mask))
    sb = crops(tifffile.imread(synth_img), tifffile.imread(synth_mask))
    sep = np.ones((ra.shape[0], 12, 3))
    io.imsave(out_png, (np.concatenate([ra, sep, sb], axis=1) * 255).astype(np.uint8))
    print(f"wrote {out_png} (left: real dense+sparse, right: synthetic; top row image, bottom row with mask outlines)")


if __name__ == "__main__":
    main(*sys.argv[1:8])
