"""Contours, closed smooth curves, tolerance-based knot selection and rasterization.

Coordinate convention (everywhere in this package): image coordinates are continuous (x, y) with
pixel (row r, col c) covering [c, c + 1) x [r, r + 1); its center is (c + 0.5, r + 0.5). Mask
contours therefore run along pixel edges, and rasterizing a closed curve fills every pixel whose
center lies inside it. Polygons are oriented clockwise as seen on screen (y down).
"""
from __future__ import annotations

import numpy as np
from skimage import draw


def smooth_closed(points, n_per: int = 8) -> np.ndarray:
    """Closed Catmull-Rom curve through `points` (the same curve the labeling app draws and
    rasterizes). Returns a dense (n * n_per, 2) polyline; fewer than 3 points are returned as is."""
    P = np.asarray(points, dtype=float)
    n = len(P)
    if n < 3:
        return P.copy()
    p0, p1, p2, p3 = np.roll(P, 1, 0), P, np.roll(P, -1, 0), np.roll(P, -2, 0)
    t = np.linspace(0.0, 1.0, n_per, endpoint=False)[None, :, None]
    seg = 0.5 * (2 * p1[:, None] + (-p0 + p2)[:, None] * t + (2 * p0 - 5 * p1 + 4 * p2 - p3)[:, None] * t ** 2
                 + (-p0 + 3 * p1 - 3 * p2 + p3)[:, None] * t ** 3)
    return seg.reshape(-1, 2)


def rasterize(points, shape, n_per: int = 8) -> np.ndarray:
    """Boolean mask of the closed smooth curve through `points` on an image of `shape` (H, W)."""
    curve = smooth_closed(points, n_per)
    m = np.zeros(shape, dtype=bool)
    if len(curve) < 3:
        return m
    rr, cc = draw.polygon(curve[:, 1] - 0.5, curve[:, 0] - 0.5, shape)
    m[rr, cc] = True
    return m

