#!/usr/bin/env python3
"""The baseline: classical, unsupervised source extraction with no training.

    python3 baseline.py /app/data/test/video.tif /app/results/predictions.npz

Rigid motion is removed by cross-correlating band-passed frames against a template, in two passes.
Somata are detected on the mean image, where an in-focus cell body is a compact bright blob: a
difference of Gaussians at the soma scale, on the log of the mean image so that the vignetting and
the neuropil's brightness gradients drop out, and its local maxima above a robust threshold are the
seeds. Each seed grows into a footprint from the pixels around it whose time courses correlate with
the seed's, measured on the movie after a wide spatial high-pass that suppresses the diffuse
neuropil. The trace is the footprint-weighted mean of that high-passed movie, as a change over a
low-percentile baseline. It exists to anchor the low end of the scale and to show the path end to
end, not to be a strong solution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

# pixels per axis when registering a frame to the template
MAX_SHIFT = 24
# the difference of Gaussians that picks out a soma on the mean image
SOMA_SIGMAS = (2.0, 5.0)
# a seed is a local maximum this many robust standard deviations above the median
SEED_Z = 3.0
# pixels, the spatial high-pass that removes the neuropil before growing footprints
HIGHPASS_SIGMA = 12.0
# pixels a footprint may extend from its seed
GROW_RADIUS = 9
# a pixel joins a footprint when its time course correlates this well with the seed's
GROW_CORR = 0.3
# a footprint below this size is discarded
MIN_PIXELS = 8


def bandpass(frame: np.ndarray) -> np.ndarray:
    return ndimage.gaussian_filter(frame, 1.5) - ndimage.gaussian_filter(frame, 8.0)


def translate(frame: np.ndarray, dy: int, dx: int) -> np.ndarray:
    result = np.zeros_like(frame)
    height, width = frame.shape
    if dy >= 0:
        source_y, target_y = slice(0, height - dy), slice(dy, height)
    else:
        source_y, target_y = slice(-dy, height), slice(0, height + dy)
    if dx >= 0:
        source_x, target_x = slice(0, width - dx), slice(dx, width)
    else:
        source_x, target_x = slice(-dx, width), slice(0, width + dx)
    result[target_y, target_x] = frame[source_y, source_x]
    return result


def register(movie: np.ndarray) -> np.ndarray:
    """Integer rigid shifts against a template, two passes, applied by zero-filled translation.

    The cross-correlation peak is the displacement of the frame relative to the template, so the
    frame is translated by its negative to bring it back."""
    frame_count = len(movie)
    shifts = np.zeros((frame_count, 2), int)
    for _ in range(2):
        aligned = np.stack(
            [translate(movie[t], -shifts[t][0], -shifts[t][1]) for t in range(frame_count)]
        )
        template = np.conj(np.fft.fft2(bandpass(aligned.mean(axis=0))))
        for t in range(frame_count):
            spectrum = np.fft.fft2(bandpass(movie[t])) * template
            correlation = np.fft.fftshift(np.real(np.fft.ifft2(spectrum)))
            center_y, center_x = np.array(correlation.shape) // 2
            window = correlation[
                center_y - MAX_SHIFT : center_y + MAX_SHIFT + 1,
                center_x - MAX_SHIFT : center_x + MAX_SHIFT + 1,
            ]
            peak_y, peak_x = np.unravel_index(np.argmax(window), window.shape)
            shifts[t] = (peak_y - MAX_SHIFT, peak_x - MAX_SHIFT)
    return np.stack([translate(movie[t], -shifts[t][0], -shifts[t][1]) for t in range(frame_count)])


def seeds(movie: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Soma candidates on the mean image, strongest first, away from the frame edge."""
    log_mean = np.log(movie.mean(axis=0) + 10.0)
    narrow = ndimage.gaussian_filter(log_mean, SOMA_SIGMAS[0])
    blob = narrow - ndimage.gaussian_filter(log_mean, SOMA_SIGMAS[1])
    peaks = (blob == ndimage.maximum_filter(blob, size=9)) & (blob > 0)
    median = np.median(blob)
    spread = np.median(np.abs(blob - median)) * 1.4826
    peak_y, peak_x = np.nonzero(peaks)
    keep = (
        (blob[peak_y, peak_x] >= median + SEED_Z * spread)
        & (peak_y > GROW_RADIUS + 2)
        & (peak_x > GROW_RADIUS + 2)
        & (peak_y < movie.shape[1] - GROW_RADIUS - 3)
        & (peak_x < movie.shape[2] - GROW_RADIUS - 3)
    )
    peak_y, peak_x = peak_y[keep], peak_x[keep]
    order = np.argsort(-blob[peak_y, peak_x])
    return peak_y[order], peak_x[order]


def extract(movie: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grow a footprint around each seed and read its trace from the high-passed movie."""
    _, height, width = movie.shape
    highpassed = np.stack(
        [frame - ndimage.gaussian_filter(frame, HIGHPASS_SIGMA) for frame in movie]
    )
    highpassed -= np.percentile(highpassed, 20, axis=0)
    smooth = ndimage.gaussian_filter1d(highpassed, 1.0, axis=0)
    radius = GROW_RADIUS
    offset_y, offset_x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disk = (offset_y**2 + offset_x**2) <= radius**2
    footprints, traces, taken = [], [], np.zeros((height, width), bool)
    for y, x in zip(*seeds(movie), strict=True):
        if taken[y, x]:
            continue
        rows = slice(y - radius, y + radius + 1)
        columns = slice(x - radius, x + radius + 1)
        seed = smooth[:, y - 1 : y + 2, x - 1 : x + 2].mean(axis=(1, 2))
        patch = smooth[:, rows, columns]
        seed_z = (seed - seed.mean()) / max(seed.std(), 1e-6)
        centered = patch - patch.mean(axis=0)
        covariance = (centered * seed_z[:, None, None]).mean(axis=0)
        correlation = covariance / np.maximum(centered.std(axis=0), 1e-6)
        member = (correlation >= GROW_CORR) & disk & ~taken[rows, columns]
        labels, _ = ndimage.label(member)
        member = labels == labels[radius, radius]
        if member.sum() < MIN_PIXELS:
            continue
        footprint = np.zeros((height, width), np.float32)
        footprint[rows, columns] = np.where(member, correlation, 0).astype(np.float32)
        taken[rows, columns] |= member
        trace = np.tensordot(highpassed, footprint / footprint.sum(), axes=((1, 2), (0, 1)))
        baseline = np.percentile(trace, 20)
        footprints.append(footprint)
        traces.append(((trace - baseline) / max(abs(baseline), 1e-6)).astype(np.float32))
    return np.stack(footprints), np.stack(traces)


def main() -> int:
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    movie = tifffile.imread(source).astype(np.float32)
    print(f"movie {movie.shape}", flush=True)
    movie = register(movie)
    print("registered", flush=True)
    footprints, traces = extract(movie)
    print(f"{len(footprints)} components", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, footprints=footprints, traces=traces)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
