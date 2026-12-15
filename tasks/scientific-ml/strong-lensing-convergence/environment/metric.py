"""Validation and scoring for spatial dark-matter substructure convergence maps.

A submission is a single floating-point NumPy .npy file at /app/results/kappa.npy of shape
(1600, 128, 128) holding predicted smoothed, log-compressed substructure convergence maps
y = log1p(kappa_s / 0.015) for each of the 1,600 held-out strong lenses.

The primary score (higher is better) is the pooled coefficient of determination R^2 over all
pixels inside the fixed scoring annulus 0.50 <= r <= 1.65 arcsec from the image center:

    R^2 = 1 - sum((y_pred - y_true)^2) / sum((y_true - mean(y_true))^2)

Because squared error is minimized uniquely by the conditional expectation, the Bayes-optimal
submission is the pixelwise posterior mean E[y(x, y) | image].

Run directly to validate a submission file locally:

    python3 /app/metric.py /app/results/kappa.npy
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import numpy as np

import simulator

N_LENSES = 1600
IMAGE_SIZE = simulator.IMAGE_SIZE
ANNULUS_MASK = simulator.ANNULUS_MASK
ANNULUS_INDICES = simulator.ANNULUS_INDICES
N_ANN = int(ANNULUS_INDICES.size)
MAX_FILE_BYTES = 140 * 1024 * 1024
MAX_ABS_VALUE = 50.0


def extract_annulus(maps: np.ndarray) -> np.ndarray:
    """Gather the N_ANN scoring-annulus pixels from shape (N, 128, 128) maps."""
    arr = np.asarray(maps)
    if arr.ndim == 2 and arr.shape[1] == N_ANN:
        return arr.astype(np.float64, copy=False)
    if arr.ndim != 3 or arr.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected shape (N, {IMAGE_SIZE}, {IMAGE_SIZE}), got {arr.shape}")
    return arr.reshape(arr.shape[0], -1)[:, ANNULUS_INDICES].astype(np.float64)


def validate_predictions(path: Path, expected_lenses: int = N_LENSES) -> tuple[np.ndarray | None, str | None]:
    """Open, verify, and extract annulus pixels from kappa.npy without following symlinks."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, f"there is no {path}"
    except OSError:
        if path.is_symlink():
            return None, f"{path} is a symbolic link"
        return None, f"{path} could not be opened"

    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, f"{path} is not a regular file"
        if info.st_size == 0:
            return None, f"{path} is empty"
        if info.st_size > MAX_FILE_BYTES:
            return None, f"{path} exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB size limit"
        with os.fdopen(os.dup(fd), "rb") as handle:
            try:
                loaded = np.load(handle, allow_pickle=False)
            except Exception as error:  # noqa: BLE001
                return None, f"{path} is not a readable NumPy .npy array ({error})"
    finally:
        os.close(fd)

    if not isinstance(loaded, np.ndarray):
        return None, f"{path} must hold a single NumPy array, not an archive"
    expected_shape = (expected_lenses, IMAGE_SIZE, IMAGE_SIZE)
    if loaded.shape != expected_shape:
        return None, f"expected shape {expected_shape}, got {loaded.shape}"
    if loaded.dtype not in (np.float16, np.float32, np.float64):
        return None, f"expected float16, float32, or float64 dtype, got {loaded.dtype}"

    for i in range(0, expected_lenses, 200):
        chunk = loaded[i : i + 200]
        if not np.isfinite(chunk).all():
            return None, f"lenses {i}..{i + len(chunk) - 1} contain non-finite values"
        if float(np.max(np.abs(chunk))) > MAX_ABS_VALUE:
            return None, f"lenses {i}..{i + len(chunk) - 1} exceed magnitude limit {MAX_ABS_VALUE:g}"
    return loaded.reshape(expected_lenses, -1)[:, ANNULUS_INDICES].astype(np.float32), None


def summarize(truth_ann: np.ndarray, pred_ann: np.ndarray) -> dict:
    """Compute pooled annulus R^2, delta-method SE across lenses, Pearson r, RMSE, and raw-kappa R^2."""
    yt = extract_annulus(truth_ann)
    yp = extract_annulus(pred_ann)
    n = yt.shape[0]
    mu_t = float(yt.mean())
    sse_i = np.mean((yp - yt) ** 2, axis=1)
    sst_i = np.mean((yt - mu_t) ** 2, axis=1)
    mse = float(sse_i.mean())
    var_t = float(sst_i.mean())
    r2 = 1.0 - mse / max(var_t, 1e-18)

    # First-order ratio delta-method standard error across independent lenses.
    if n > 1 and var_t > 0.0:
        ratio = mse / var_t
        infl = (sse_i - ratio * sst_i) / var_t
        se = float(infl.std(ddof=1) / np.sqrt(n))
    else:
        se = 0.0

    mu_p = float(yp.mean())
    dp = yp - mu_p
    dt = yt - mu_t
    cov = float(np.mean(dp * dt))
    var_p = float(np.mean(dp * dp))
    corr = cov / float(np.sqrt(max(var_p * var_t, 1e-18)))

    # Diagnostic uncompressed convergence R^2 via exact inverse map expm1(y) * KAPPA_NORM.
    kt = np.expm1(yt) * simulator.KAPPA_NORM
    kp = np.expm1(np.clip(yp, -0.5, 6.0)) * simulator.KAPPA_NORM
    raw_var = float(np.mean((kt - kt.mean()) ** 2))
    raw_r2 = 1.0 - float(np.mean((kp - kt) ** 2)) / max(raw_var, 1e-18)

    # Per-lens correlation on lenses carrying substantial substructure mass.
    lens_peak = yt.max(axis=1)
    hi = lens_peak >= float(np.median(lens_peak))
    hi_sse = float(sse_i[hi].mean())
    hi_sst = float(np.mean((yt[hi] - yt[hi].mean()) ** 2))
    hi_r2 = 1.0 - hi_sse / max(hi_sst, 1e-18)

    return {
        "lenses": int(n),
        "r2": float(r2),
        "standard_error": se,
        "pearson_r": float(corr),
        "rmse": float(np.sqrt(mse)),
        "raw_kappa_r2": float(raw_r2),
        "top_half_r2": float(hi_r2),
    }


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print("usage: python3 metric.py <kappa.npy> [truth.npy]", file=sys.stderr)
        return 2
    pred_path = Path(argv[1])
    truth = np.load(argv[2], allow_pickle=False) if len(argv) == 3 else None
    expected = int(truth.shape[0]) if truth is not None else N_LENSES
    pred_ann, error = validate_predictions(pred_path, expected_lenses=expected)
    if error is not None:
        print(f"invalid: {error}")
        return 1
    print(f"valid file with {expected} maps ({N_ANN} annulus pixels each)")
    if truth is not None:
        st = summarize(truth, pred_ann)
        print(
            f"r2: {st['r2']:.5f} +/- {st['standard_error']:.5f} "
            f"(pearson_r={st['pearson_r']:.5f}, rmse={st['rmse']:.5f}, "
            f"raw_kappa_r2={st['raw_kappa_r2']:.5f}, top_half_r2={st['top_half_r2']:.5f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
