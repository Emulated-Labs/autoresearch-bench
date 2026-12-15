"""Build the deterministic agent data files or the judge held-out convergence maps.

    python3 prepare.py agent --out /app/data
    python3 prepare.py judge --out /tests/data

The `agent` command downloads the GalSim COSMOS HST/ACS F814W (I < 23.5) real galaxy archive
(CC-BY 4.0, Zenodo record 3242143) using parallel HTTP Range slices with retry/resume, checks its
exact MD5 digest, decompresses galaxy FITS files with pigz when available, cleans 64x64 postage
stamps deterministically in parallel, creates four pairwise-disjoint stamp pools (train sources,
train foregrounds, test sources, test foregrounds), and renders 1,600 held-out 128x128 test
lenses. The `judge` command reproduces only the annulus target convergence values and split labels
from seeds without downloading any archive.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request

import numpy as np

import metric
import simulator

COSMOS_URL = "https://zenodo.org/api/records/3242143/files/COSMOS_23.5_training_sample.tar.gz/content"
COSMOS_MD5 = "b9da57149f21238e4544125dad27933b"

N_PUBLIC = 800
N_PRIVATE = 800
N_LENSES = N_PUBLIC + N_PRIVATE
N_TRAIN_SOURCES = 33000
STAMP_SIZE = simulator.SOURCE_SIZE

SPLIT_SEED = 628318530717958647
PARTS_SEED = 271828182845904523
LENS_SEED = 161803398874989484
PRIOR_MEAN_SEED = 900109

_TEST_SRC: np.ndarray | None = None
_TEST_FG: np.ndarray | None = None
_SEEDS: list[np.random.SeedSequence] | None = None
_EXTRACT_ROOT: Path | None = None


def split_parts() -> list[str]:
    if N_LENSES != metric.N_LENSES:
        raise RuntimeError(f"N_LENSES ({N_LENSES}) differs from metric.N_LENSES ({metric.N_LENSES})")
    rng = np.random.default_rng(PARTS_SEED)
    parts = ["public"] * N_PUBLIC + ["private"] * N_PRIVATE
    order = rng.permutation(N_LENSES)
    return [parts[int(i)] for i in order]


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    pos = offset
    while view:
        written = os.pwrite(fd, view, pos)
        if written <= 0:
            raise OSError("short pwrite returned 0 bytes")
        pos += written
        view = view[written:]


def _probe_range(url: str) -> int | None:
    req = urllib.request.Request(url, headers={"User-Agent": "cosmos-lens-prepare/1.0", "Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status == 206:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    total_str = cr.rsplit("/", 1)[1].strip()
                    if total_str.isdigit():
                        return int(total_str)
    except OSError:
        return None
    return None


def _download_single(dest: Path, t0: float) -> None:
    next_log = 512 * 1024 * 1024
    for attempt in range(1, 7):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "cosmos-lens-prepare/1.0"}
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(COSMOS_URL, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have > 0 and resp.status != 206:
                    have = 0
                expected = int(resp.headers.get("Content-Length", "0")) + have
                mode = "ab" if have > 0 else "wb"
                with open(dest, mode) as handle:
                    while True:
                        chunk = resp.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        have += len(chunk)
                        if have >= next_log:
                            mb = have / (1024 * 1024)
                            print(f"downloaded {mb:.0f} MiB ({mb / max(time.time() - t0, 0.1):.1f} MiB/s)", flush=True)
                            next_log += 512 * 1024 * 1024
                if expected == 0 or have >= expected:
                    return
        except OSError as error:
            print(f"single-stream attempt {attempt} interrupted at {have / (1024 * 1024):.0f} MiB: {error}", flush=True)
            if attempt == 6:
                raise
            time.sleep(3 * attempt)


def download_cosmos(dest: Path, n_streams: int = 8, n_slices: int = 32) -> None:
    """Download COSMOS 23.5 archive via parallel HTTP Range slices and verify exact MD5."""
    t0 = time.time()
    total = _probe_range(COSMOS_URL)
    if total is not None and total > 64 * 1024 * 1024:
        print(f"downloading {total / 1e9:.3f} GB across {n_streams} parallel HTTP Range streams...", flush=True)
        with open(dest, "wb") as init_f:
            init_f.truncate(total)
        slice_size = (total + n_slices - 1) // n_slices
        ranges = [(i * slice_size, min((i + 1) * slice_size - 1, total - 1)) for i in range(n_slices)]
        fd = os.open(dest, os.O_RDWR)
        lock = threading.Lock()
        state = {"done": 0, "next_log": 512 * 1024 * 1024}

        def fetch_slice(start: int, end: int) -> None:
            pos = start
            for attempt in range(1, 7):
                headers = {"User-Agent": "cosmos-lens-prepare/1.0", "Range": f"bytes={pos}-{end}"}
                req = urllib.request.Request(COSMOS_URL, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        if resp.status != 206:
                            raise OSError(f"expected HTTP 206, got {resp.status}")
                        while pos <= end:
                            chunk = resp.read(min(2 * 1024 * 1024, end - pos + 1))
                            if not chunk:
                                break
                            _pwrite_all(fd, chunk, pos)
                            pos += len(chunk)
                            with lock:
                                state["done"] += len(chunk)
                                if state["done"] >= state["next_log"]:
                                    mb = state["done"] / (1024 * 1024)
                                    print(f"downloaded {mb:.0f} MiB ({mb / max(time.time() - t0, 0.1):.1f} MiB/s)", flush=True)
                                    state["next_log"] += 512 * 1024 * 1024
                    if pos > end:
                        return
                except OSError as error:
                    if attempt == 6:
                        raise RuntimeError(f"slice {start}-{end} failed: {error}") from error
                    time.sleep(min(2.0 * attempt, 12.0))

        try:
            with ThreadPoolExecutor(max_workers=n_streams) as pool:
                futs = [pool.submit(fetch_slice, s, e) for s, e in ranges]
                for fut in as_completed(futs):
                    fut.result()
        except Exception as error:  # noqa: BLE001
            print(f"parallel download failed ({error}), falling back to single-stream resume", flush=True)
            os.close(fd)
            dest.unlink(missing_ok=True)
            _download_single(dest, t0)
        else:
            os.close(fd)
    else:
        _download_single(dest, t0)

    digest = hashlib.md5()
    with open(dest, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    got = digest.hexdigest()
    if got != COSMOS_MD5:
        raise RuntimeError(f"COSMOS archive MD5 mismatch: expected {COSMOS_MD5}, got {got}")
    print(f"verified COSMOS archive ({dest.stat().st_size / 1e9:.3f} GB, md5 {got}) in {time.time() - t0:.1f}s", flush=True)


def _clean_file_worker(task: tuple[str, list[tuple[int, float, float]]]) -> list[np.ndarray]:
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter, shift

    assert _EXTRACT_ROOT is not None
    name, rows = task
    s = STAMP_SIZE
    center = 0.5 * (s - 1)
    yy, xx = np.mgrid[:s, :s] - center
    rr = np.hypot(xx, yy)
    taper = np.clip((31.0 - rr) / 7.0, 0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * taper)).astype(np.float32)
    core_mask = rr <= 18.0
    core_sqrt = float(np.sqrt(core_mask.sum()))
    edge_mask = (rr >= 24.0) & (rr <= 30.0)

    kept: list[np.ndarray] = []
    with fits.open(_EXTRACT_ROOT / name, memmap=False) as hdul:
        for hdu_idx, noise_var, noise_mean in rows:
            raw = np.asarray(hdul[hdu_idx].data, dtype=np.float32)
            if raw.ndim != 2 or not np.isfinite(raw).all():
                continue
            h_img, w_img = raw.shape
            if min(h_img, w_img) < 36:
                continue
            if not np.isfinite(noise_var) or noise_var <= 0.0:
                continue
            img = raw - noise_mean
            canvas = np.zeros((s, s), dtype=np.float32)
            cy, cx = h_img // 2, w_img // 2
            y0, y1 = max(0, cy - s // 2), min(h_img, cy + s // 2)
            x0, x1 = max(0, cx - s // 2), min(w_img, cx + s // 2)
            dy0 = s // 2 - (cy - y0)
            dx0 = s // 2 - (cx - x0)
            canvas[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = img[y0:y1, x0:x1]

            sm = gaussian_filter(canvas, sigma=1.2)
            win = sm[20:44, 20:44]
            py, px = np.unravel_index(int(np.argmax(win)), win.shape)
            py += 20
            px += 20
            peak = float(sm[py, px])
            if peak <= 0.0:
                continue
            if np.hypot(py - center, px - center) > 10.0:
                continue
            snr = float(canvas[core_mask].sum()) / (np.sqrt(noise_var) * core_sqrt)
            if snr < 20.0:
                continue
            if float(sm[edge_mask].max()) > 0.55 * peak:
                continue
            centered = shift(canvas, shift=(center - py, center - px), order=1, mode="constant", cval=0.0)
            kept.append(((centered * taper) / peak).astype(np.float16))
    return kept


def extract_clean_stamps(archive_path: Path, work_dir: Path, workers: int) -> np.ndarray:
    """Decompress and deterministically clean 64x64 real galaxy postage stamps in parallel."""
    from astropy.io import fits

    global _EXTRACT_ROOT
    t0 = time.time()
    extract_dir = work_dir / "cosmos"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("pigz") and shutil.which("tar"):
        subprocess.run(
            ["tar", "-I", "pigz", "-xf", str(archive_path), "--exclude=*PSF*", "-C", str(extract_dir)],
            check=True,
        )
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and "PSF" not in m.name]
            tf.extractall(extract_dir, members=members, filter="data")
    print(f"extracted COSMOS FITS files in {time.time() - t0:.1f}s", flush=True)

    root = next(extract_dir.rglob("real_galaxy_catalog_23.5.fits")).parent
    cat = fits.getdata(root / "real_galaxy_catalog_23.5.fits")
    by_file: dict[str, list[tuple[int, float, float]]] = {}
    for i in range(len(cat)):
        name = str(cat["GAL_FILENAME"][i]).strip()
        by_file.setdefault(name, []).append((int(cat["GAL_HDU"][i]), float(cat["NOISE_VARIANCE"][i]), float(cat["NOISE_MEAN"][i])))
    tasks = [(name, by_file[name]) for name in sorted(by_file)]

    t1 = time.time()
    _EXTRACT_ROOT = root
    n_proc = max(1, min(workers, os.cpu_count() or 1, len(tasks)))
    if n_proc > 1:
        with multiprocessing.get_context("fork").Pool(n_proc) as pool:
            groups = pool.map(_clean_file_worker, tasks)
    else:
        groups = [_clean_file_worker(item) for item in tasks]
    stamps = [st for grp in groups for st in grp]
    print(f"cleaned {len(stamps)}/{len(cat)} COSMOS stamps in {time.time() - t1:.1f}s ({n_proc} workers)", flush=True)
    return np.stack(stamps, axis=0)


def _render_lens_worker(index: int) -> tuple[int, np.ndarray]:
    assert _TEST_SRC is not None and _TEST_FG is not None and _SEEDS is not None
    rng = np.random.default_rng(_SEEDS[index])
    img, _ = simulator.simulate_lens(rng, _TEST_SRC[index], _TEST_FG[index])
    return index, img


def _judge_lens_worker(index: int) -> tuple[int, np.ndarray]:
    assert _SEEDS is not None
    rng = np.random.default_rng(_SEEDS[index])
    _, hx, hy, amp4, rs, _ = simulator.draw_lens_and_subhalos(rng)
    target = simulator.render_target_kappa(hx, hy, amp4, rs)
    return index, target.ravel()[simulator.ANNULUS_INDICES]


def estimate_prior_mean_map(n_draws: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(PRIOR_MEAN_SEED)
    acc = np.zeros((simulator.IMAGE_SIZE, simulator.IMAGE_SIZE), dtype=np.float64)
    for _ in range(n_draws):
        _, hx, hy, amp4, rs, _ = simulator.draw_lens_and_subhalos(rng)
        acc += simulator.render_target_kappa(hx, hy, amp4, rs)
    return np.where(simulator.ANNULUS_MASK, acc / n_draws, 0.0).astype(np.float16)


def build_agent(out_dir: Path, stamps_cache: Path | None, workers: int) -> None:
    global _TEST_SRC, _TEST_FG, _SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)
    if stamps_cache is not None and stamps_cache.is_file():
        stamps = np.load(stamps_cache, allow_pickle=False)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="cosmos-conv-"))
        try:
            archive = tmp / "cosmos235.tar.gz"
            download_cosmos(archive)
            stamps = extract_clean_stamps(archive, tmp, workers)
            archive.unlink(missing_ok=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    need = 2 * N_LENSES + N_TRAIN_SOURCES + 10000
    if len(stamps) < need:
        raise RuntimeError(f"expected at least {need} clean stamps, got {len(stamps)}")

    perm = np.random.default_rng(SPLIT_SEED).permutation(len(stamps))
    test_src = np.ascontiguousarray(stamps[perm[:N_LENSES]])
    test_fg = np.ascontiguousarray(stamps[perm[N_LENSES : 2 * N_LENSES]])
    train_src = np.ascontiguousarray(stamps[perm[2 * N_LENSES : 2 * N_LENSES + N_TRAIN_SOURCES]])
    train_fg = np.ascontiguousarray(stamps[perm[2 * N_LENSES + N_TRAIN_SOURCES :]])
    del stamps

    np.save(out_dir / "train_sources.npy", train_src)
    np.save(out_dir / "train_foregrounds.npy", train_fg)
    print(f"wrote train_sources {train_src.shape} and train_foregrounds {train_fg.shape}", flush=True)
    del train_src, train_fg

    t0 = time.time()
    seeds = np.random.SeedSequence(LENS_SEED).spawn(N_LENSES)
    images = np.empty((N_LENSES, simulator.IMAGE_SIZE, simulator.IMAGE_SIZE), dtype=np.float32)
    _TEST_SRC = test_src
    _TEST_FG = test_fg
    _SEEDS = seeds
    n_proc = max(1, min(workers, os.cpu_count() or 1, N_LENSES))
    if n_proc > 1:
        with multiprocessing.get_context("fork").Pool(n_proc) as pool:
            for done, (idx, img) in enumerate(pool.imap_unordered(_render_lens_worker, range(N_LENSES), chunksize=16), 1):
                images[idx] = img
                if done % 400 == 0 or done == N_LENSES:
                    print(f"rendered {done}/{N_LENSES} test lenses ({time.time() - t0:.1f}s)", flush=True)
    else:
        for idx in range(N_LENSES):
            _, img = _render_lens_worker(idx)
            images[idx] = img

    np.save(out_dir / "test_images.npy", images)
    mean_map = estimate_prior_mean_map(2000)
    sample = np.broadcast_to(mean_map[None], (N_LENSES, simulator.IMAGE_SIZE, simulator.IMAGE_SIZE)).copy()
    np.save(out_dir / "sample_kappa.npy", sample)
    print(f"wrote test_images {images.shape} and sample_kappa {sample.shape}", flush=True)


def build_judge(out_dir: Path, workers: int) -> None:
    global _SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(LENS_SEED).spawn(N_LENSES)
    truth_ann = np.empty((N_LENSES, simulator.ANNULUS_INDICES.size), dtype=np.float32)
    _SEEDS = seeds
    n_proc = max(1, min(workers, os.cpu_count() or 1, N_LENSES))
    if n_proc > 1:
        with multiprocessing.get_context("fork").Pool(n_proc) as pool:
            for idx, vec in pool.imap_unordered(_judge_lens_worker, range(N_LENSES), chunksize=32):
                truth_ann[idx] = vec
    else:
        for idx in range(N_LENSES):
            _, vec = _judge_lens_worker(idx)
            truth_ann[idx] = vec
    parts = split_parts()
    np.save(out_dir / "truth.npy", truth_ann)
    (out_dir / "parts.json").write_text(json.dumps(parts) + "\n")
    print(f"wrote truth.npy {truth_ann.shape} ({parts.count('public')} public, {parts.count('private')} private)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("agent", "judge"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stamps-cache", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "agent":
        build_agent(args.out, args.stamps_cache, args.workers)
    else:
        build_judge(args.out, args.workers)


if __name__ == "__main__":
    main()
