#!/usr/bin/env python3
"""The classical baseline: no training, no ML.

For every test image: build a dark-pixel trace mask, locate the four trace
rows by horizontal projection, estimate the pixel-per-millimeter scale from
the background grid periodicity, read each lead's waveform as the median
trace y per column inside its layout window (3x4 layout plus full-width
rhythm lead II), and convert pixels to millivolts with the standard
25 mm/s and 10 mm/mV calibration. Failures fall back to zeros for that
record (the metric's vertical-offset removal makes zeros a neutral guess).

Usage: python3 baseline.py /app/data predictions.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# 3x4 layout: row index, column index for the 2.5 s leads
LAYOUT = {"I": (0, 0), "aVR": (0, 1), "V1": (0, 2), "V4": (0, 3),
          "II": (1, 0), "aVL": (1, 1), "V2": (1, 2), "V5": (1, 3),
          "III": (2, 0), "aVF": (2, 1), "V3": (2, 2), "V6": (2, 3)}


def load_rgb(path, max_w=2400):
    im = Image.open(path).convert("RGB")
    if im.size[0] > max_w:
        s = max_w / im.size[0]
        im = im.resize((max_w, round(im.size[1] * s)), Image.BILINEAR)
    return np.asarray(im).astype(np.int16)


def trace_mask(rgb):
    """Dark, low-chroma pixels: the ink of the trace (grid is red or pale).
    Threshold from the paper's own brightness range so scan texture and
    exposure differences do not swallow the mask."""
    mx = rgb.max(axis=2)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    reddish = (r - np.maximum(g, b)) > 25
    lo, hi = np.percentile(mx, [1, 90])
    thresh = lo + 0.45 * (hi - lo)
    dark = mx < min(thresh, np.percentile(mx, 8))
    return dark & ~reddish


def grid_px_per_mm(rgb):
    """Estimate the small-grid pitch (1 mm) from vertical grid lines.
    The printed page is ~280 mm wide, so the pitch is constrained to the
    plausible band implied by the image width (rejects noise periodicity)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grid = ((r - np.maximum(g, b)) > 12) | (rgb.max(axis=2) < 235) & (rgb.min(axis=2) > 140)
    col = grid.mean(axis=0)
    col = col - col.mean()
    n = len(col)
    ac = np.correlate(col, col, mode="full")[n - 1:]
    w = rgb.shape[1]
    lo, hi = max(3, int(w / 360)), min(len(ac) - 1, int(w / 190))
    if hi <= lo + 1:
        return None
    pk = lo + int(np.argmax(ac[lo:hi]))
    return float(pk) if ac[pk] > 0 else None


def row_bands(mask, n_rows=4):
    proj = mask.sum(axis=1).astype(float)
    if proj.sum() == 0:
        return None
    k = max(3, mask.shape[0] // 200)
    kern = np.ones(k) / k
    sm = np.convolve(proj, kern, mode="same")
    bands = []
    work = sm.copy()
    guard = mask.shape[0] // 12
    for _ in range(n_rows):
        c = int(np.argmax(work))
        if work[c] <= 0:
            break
        bands.append(c)
        lo, hi = max(0, c - guard), min(len(work), c + guard)
        work[lo:hi] = 0
    if len(bands) < n_rows:
        return None
    return sorted(bands)


def read_row(mask, center, half):
    """Per-column trace y near a row center, following the ink cluster
    closest to the previous column's y (rejects lead-label text). NaN when
    a column has no ink."""
    lo, hi = max(0, center - half), min(mask.shape[0], center + half)
    band = mask[lo:hi]
    h, w = band.shape
    ys = np.full(w, np.nan)
    idx = np.arange(h)
    prev = None
    for x in range(w):
        col = idx[band[:, x]]
        if len(col) == 0:
            continue
        # split into clusters at vertical gaps
        splits = np.flatnonzero(np.diff(col) > 3)
        clusters = np.split(col, splits + 1)
        cents = np.array([c.mean() for c in clusters])
        if prev is None:
            pick = int(np.argmin(np.abs(cents - (center - lo))))
        else:
            pick = int(np.argmin(np.abs(cents - prev)))
        y = float(np.median(clusters[pick]))
        # a jump beyond 12 px that immediately abandons the track is more
        # likely text; keep tracking from the old position
        if prev is not None and abs(y - prev) > half:
            continue
        ys[x] = y + lo
        prev = y
    return ys


def interp_nan(y):
    n = len(y)
    good = np.isfinite(y)
    if good.sum() == 0:
        return None
    return np.interp(np.arange(n), np.flatnonzero(good), y[good])


def digitize(path, fs, rows_per_lead):
    rgb = load_rgb(path)
    # confidence gate: the extractor helps on clean digital renders and hurts
    # on scans and photos, where it does worse than zeros. A clean render has
    # a far whiter background than the other conditions, so only pages past
    # this white fraction are attempted, and the rest fall back to zeros.
    if float((rgb.max(axis=2) > 235).mean()) < 0.93:
        return None
    mask = trace_mask(rgb)
    # image borders and frames read as ink; trim a small margin
    m = max(4, mask.shape[0] // 150)
    mask[:m, :] = False
    mask[-m:, :] = False
    mask[:, :m] = False
    mask[:, -m:] = False
    ppm = grid_px_per_mm(rgb)
    bands = row_bands(mask)
    if bands is None or ppm is None or ppm <= 0:
        return None
    half = max(8, int(11 * ppm))
    out = {}
    rows_px = {}
    windows = {}
    for i in range(4):
        lo, hi = max(0, bands[i] - half), min(mask.shape[0], bands[i] + half)
        colhit = np.flatnonzero(mask[lo:hi].sum(axis=0) > 0)
        if len(colhit) < 100:
            return None
        # each row starts with a ~5 mm calibration pulse; the trace runs
        # from the pulse's end to the rightmost ink and spans 10 s
        x0 = int(colhit[0]) + int(round(5 * ppm))
        x1 = int(colhit[-1]) + 1
        if x1 - x0 < 50 * ppm:
            return None
        windows[i] = (x0, x1)
        rows_px[i] = interp_nan(read_row(mask, bands[i], half))
        if rows_px[i] is None:
            return None
    for lead in LEADS:
        rown, coln = LAYOUT[lead]
        n = rows_per_lead[lead]
        if lead == "II":
            x0, x1 = windows[3]
            seg = rows_px[3][x0:x1]
        else:
            x0, x1 = windows[rown]
            span = (x1 - x0) / 4.0
            a = int(round(x0 + coln * span))
            b = int(round(x0 + (coln + 1) * span))
            seg = rows_px[rown][a:b]
        if len(seg) < 8:
            return None
        xs = np.linspace(0, len(seg) - 1, n)
        yv = np.interp(xs, np.arange(len(seg)), seg)
        # remove a linear baseline (slight rotation of a scanned page reads
        # as a linear drift); fit on the middle quantiles so QRS spikes do
        # not tilt it
        q1, q3 = np.percentile(yv, [20, 80])
        sel = (yv >= q1) & (yv <= q3)
        if sel.sum() > 16:
            coef = np.polyfit(xs[sel], yv[sel], 1)
            base = np.polyval(coef, xs)
        else:
            base = np.full(n, np.median(yv))
        mv = (base - yv) / (ppm * 10.0)  # 10 mm per mV
        out[lead] = np.clip(mv, -3.0, 3.0)
    return out


def main(data_dir, out_csv):
    data_dir = Path(data_dir)
    meta = {}
    with open(data_dir / "test.csv") as f:
        for r in csv.DictReader(f):
            meta.setdefault(r["id"], {})[r["lead"]] = int(r["number_of_rows"])
            meta[r["id"]]["fs"] = int(r["fs"])
    n_ok = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "value"])
        for rid in sorted(meta, key=int):
            rows_per_lead = {ld: meta[rid][ld] for ld in LEADS}
            img = data_dir / "test" / f"{rid}.jpg"
            try:
                sig = digitize(img, meta[rid]["fs"], rows_per_lead)
            except Exception:
                sig = None
            if sig is not None:
                n_ok += 1
            for lead in LEADS:
                n = rows_per_lead[lead]
                vals = sig[lead] if sig is not None else np.zeros(n)
                vals = np.clip(np.nan_to_num(vals, nan=0.0), -8, 8)
                for i in range(n):
                    w.writerow([f"{rid}_{i}_{lead}", f"{vals[i]:.4f}"])
    print(f"baseline: digitized {n_ok}/{len(meta)} records (rest zero-filled)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
