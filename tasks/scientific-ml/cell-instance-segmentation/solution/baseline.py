#!/usr/bin/env python3
"""The classical baseline: no training and no labels. An Otsu threshold and connected components on
every test image, inverting images with a bright background. Writes a predictions CSV.

Usage: python baseline.py <data-dir> <out.csv>
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image


def otsu(gray):
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b = w_b = 0.0
    best_t, best_var = 128, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0 or w_b == total:
            continue
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / (total - w_b)
        var = w_b * (total - w_b) * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def rle_encode(mask):
    pixels = mask.flatten(order="F")
    pad = np.concatenate([[0], pixels, [0]])
    runs = np.where(pad[1:] != pad[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def main(data_dir, out_csv):
    test = sorted(Path(data_dir, "test", "data").glob("*.png"))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "predicted"])
        for p in test:
            img = np.array(Image.open(p).convert("L"))
            if img.mean() > 127:          # bright background -> invert
                img = 255 - img
            t = otsu(img)
            fg = img > t
            lab, n = ndimage.label(fg)
            rows = 0
            for i in range(1, n + 1):
                m = lab == i
                if m.sum() < 30:          # drop specks
                    continue
                w.writerow([p.stem, rle_encode(m)])
                rows += 1
            if rows == 0:
                w.writerow([p.stem, ""])
    print(f"baseline predictions -> {out_csv} ({len(test)} images)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
