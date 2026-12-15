#!/usr/bin/env python3
"""Build a train/test dataset of synthetic images with single-label masks (top-most cell wins).

Each sample is either a dense-colony image (generate.py, cells never overlap) or an overlapping
image (generate_overlap.py, whose mask.tif is the top-most label). Sizes, cell counts, noise level
and layout parameters are randomized per sample, over ranges of this script's own: they are not
those of the graded images, which /app/evaluator/generate.py samples. Writes
  <out>/{train,test}/images/<name>.tif, <out>/{train,test}/masks/<name>.tif, <out>/manifest.json

Usage: make_dataset.py --out out/dataset --train 200 --test 40 --sizes 512x512 256x256 128x256 256x512 --workers 8
"""
from __future__ import annotations

import argparse
import re
import shlex
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_PER_PX2 = 1024 / (2056 * 2056)   # the real image's cell density


def run_sample(job: dict) -> dict:
    tmp = os.path.join(job["out"], "_tmp", job["name"])
    os.makedirs(tmp, exist_ok=True)
    if job["style"] == "dense":
        cmd = [sys.executable, os.path.join(HERE, "generate.py"), "--out", tmp, "--shape", str(job["height"]), str(job["width"]),
               "--n-cells", str(job["n_cells"]), "--mat-cell-fraction", f"{job['mat_cell_fraction']:.3f}",
               "--sprout-frac", f"{job['sprout_frac']:.3f}", "--noise-scale", f"{job['noise_scale']:.3f}",
               "--waviness", f"{job['waviness']:.2f}", "--seed", str(job["seed"])]
    else:
        cmd = [sys.executable, os.path.join(HERE, "generate_overlap.py"), "--out", tmp, "--shape", str(job["height"]), str(job["width"]),
               "--n-cells", str(job["n_cells"]), "--length-scale", f"{job['length_scale']:.3f}",
               "--cross-prob", f"{job['cross_prob']:.3f}", "--max-overlap", f"{job['max_overlap']:.3f}",
               "--bundle-prob", f"{job['bundle_prob']:.3f}", "--noise-scale", f"{job['noise_scale']:.3f}", "--seed", str(job["seed"])]
    cmd += shlex.split(job.get("extra", ""))
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    ok = res.returncode == 0 and os.path.isfile(os.path.join(tmp, "image.tif")) and os.path.isfile(os.path.join(tmp, "mask.tif"))
    result = dict(job, ok=ok, seconds=round(time.time() - t0, 1))
    if ok:
        split = job["split"]
        shutil.move(os.path.join(tmp, "image.tif"), os.path.join(job["out"], split, "images", job["name"] + ".tif"))
        shutil.move(os.path.join(tmp, "mask.tif"), os.path.join(job["out"], split, "masks", job["name"] + ".tif"))
        meta = json.load(open(os.path.join(tmp, "meta.json")))
        result["n_cells_actual"] = meta["n_cells"]
        result["fg_fraction"] = round(meta["fg_fraction"], 4)
    else:
        result["error"] = (res.stderr or res.stdout)[-2000:]
    shutil.rmtree(tmp, ignore_errors=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--sizes", nargs="+", default=["512x512", "256x256", "128x256", "256x512"], help="HxW per size class")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--style", choices=["mixed", "dense", "overlap"], default="mixed",
                    help="mixed alternates dense-colony and overlapping samples")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--extra", default="", help="arguments appended to every generator call, e.g. '--downscale 3 --composite --smooth-px 1.5'")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    m = re.search(r"--downscale\s+(\d+)", args.extra)
    downscale = int(m.group(1)) if m else 1      # the canvas is that many times larger, so the cell count follows
    for split in ("train", "test"):
        for sub in ("images", "masks"):
            os.makedirs(os.path.join(args.out, split, sub), exist_ok=True)
    jobs = []
    seed = args.seed
    for split, n in (("train", args.train), ("test", args.test)):
        per_size = n // len(args.sizes)
        for size in args.sizes:
            height, width = (int(v) for v in size.lower().split("x"))
            for k in range(per_size):
                seed += 1
                style = args.style if args.style != "mixed" else ("dense" if (len(jobs) % 2 == 0) else "overlap")
                n_cells = int(round(CELLS_PER_PX2 * height * width * rng.uniform(0.6, 1.3) * downscale ** 2))
                job = dict(split=split, size=size, height=height, width=width, style=style, seed=seed, out=args.out, extra=args.extra,
                           n_cells=max(6, n_cells), noise_scale=float(rng.uniform(0.6, 1.6)),
                           name=f"{split}_{len(jobs):03d}_{style}_{height}x{width}")
                if style == "dense":
                    job.update(mat_cell_fraction=float(rng.uniform(0.3, 0.6)), sprout_frac=float(rng.uniform(0.06, 0.2)),
                               waviness=float(rng.uniform(2.0, 4.0)))
                else:
                    job.update(length_scale=float(rng.uniform(1.0, 1.4)), cross_prob=float(rng.uniform(0.3, 0.8)),
                               max_overlap=float(rng.uniform(0.25, 0.45)), bundle_prob=float(rng.uniform(0.25, 0.55)))
                jobs.append(job)
    # shuffle so that big and small images are interleaved across workers
    order = rng.permutation(len(jobs))
    jobs = [jobs[i] for i in order]
    print(f"{len(jobs)} samples, {args.workers} workers", flush=True)
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_sample, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r['name']} {'ok' if r['ok'] else 'FAILED'} {r['seconds']}s "
                  f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
            if not r["ok"]:
                print(r["error"][-400:], flush=True)
    results.sort(key=lambda r: r["name"])
    for r in results:
        r.pop("out", None)
    json.dump({"cells_per_px2": CELLS_PER_PX2, "samples": results}, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    n_ok = sum(r["ok"] for r in results)
    print(f"done: {n_ok}/{len(results)} samples ok in {(time.time() - t0) / 60:.1f} min", flush=True)
    shutil.rmtree(os.path.join(args.out, "_tmp"), ignore_errors=True)


if __name__ == "__main__":
    main()
