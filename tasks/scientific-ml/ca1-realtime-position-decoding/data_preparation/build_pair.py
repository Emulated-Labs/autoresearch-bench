"""Build one day-A to day-B pair of the cross-day decoding task from the raw deposit.

    python3 build_pair.py --raw-root <deposit>/CA1_recordings/97289 --day-a 20210316 --day-b 20210322
                          [--calibration-minutes 5] [--dev-end-minutes 15]
                          --out <pairs_dir>/20210316_to_20210322

The raw root is the deposit's folder for mouse 97289, one subfolder per session. Every pair has the
same layout, so swapping pairs is copying one folder in:

    agent/pair.json                         dates, gap, rates, plane depths, box sizes, the split
    agent/day_a/frames.tif                  day A, every raw int16 frame, planes interleaved
    agent/day_a/tracking.csv                day A head-position labels in the arena frame
    agent/day_b_calibration/frames.tif      day B, the first calibration minutes
    agent/day_b_calibration/tracking.csv
    judge/day_b_stream/frames.tif           day B after the calibration block: dev, then test
    judge/day_b_stream/tracking.csv         the truth for the stream (never in agent/)
    judge/split.json                        where dev ends and test begins in the stream
    sha256.txt

Day B's labels are computed over the whole session and then sliced, so the calibration and stream
labels are exactly what a single-session labelling would give.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os

import numpy as np
import tifffile

import arena_labels

def session_files(raw_root: str, session: str) -> tuple[list[str], list[str]]:
    """Raw TIFFs and DeepLabCut CSVs (unfiltered) of a session, in recording order."""
    folder = os.path.join(raw_root, session)
    tiffs = sorted(glob.glob(os.path.join(folder, "*.tif")))
    csvs = glob.glob(os.path.join(folder, "*DLC*.csv"))
    tracking = sorted(path for path in csvs if "filtered" not in path)
    return tiffs, tracking


def plane_depths(tiff_path: str) -> list[float] | None:
    """ScanImage's two focal depths in micrometres, when the header carries them."""
    with tifffile.TiffFile(tiff_path) as tiff:
        metadata = tiff.scanimage_metadata or {}
    depths = metadata.get("FrameData", {}).get("SI.hStackManager.zs")
    return [float(depth) for depth in depths] if depths is not None else None


def write_frames(tiffs: list[str], ranges: list[tuple[int, int, str]]) -> None:
    """Stream the pages once, in order, and write page ranges [start, end) to their own TIFF
    files, stopping after the last page any range needs."""
    for _, _, path in ranges:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    writers = [(start, end, tifffile.TiffWriter(path, bigtiff=True)) for start, end, path in ranges]
    last_page = max(end for _, end, _ in ranges)

    page_index = 0
    for tiff_path in tiffs:
        with tifffile.TiffFile(tiff_path) as tiff:
            for page in tiff.pages:
                if page_index >= last_page:
                    break
                image = page.asarray()
                for start, end, writer in writers:
                    if start <= page_index < end:
                        writer.write(image, contiguous=True)
                page_index += 1
        if page_index >= last_page:
            break

    for _, _, writer in writers:
        writer.close()


def even_frames(minutes: float) -> int:
    """Frames in `minutes`, rounded to an even count so plane 0 stays on even frames."""
    return int(round(minutes * 60 * arena_labels.FRAME_RATE_HZ / 2)) * 2


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, help="the deposit's CA1_recordings/97289 folder")
    parser.add_argument("--day-a", required=True)
    parser.add_argument("--day-b", required=True)
    parser.add_argument("--calibration-minutes", type=float, default=5.0)
    parser.add_argument("--dev-end-minutes", type=float, default=15.0)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="keep only the first N frames of each session (a small pair for testing the pipeline)",
    )
    args = parser.parse_args()

    calibration_frames = even_frames(args.calibration_minutes)
    dev_end_frame = even_frames(args.dev_end_minutes)
    agent, judge = os.path.join(args.out, "agent"), os.path.join(args.out, "judge")

    tiffs_a, tracking_a = session_files(args.raw_root, args.day_a)
    tiffs_b, tracking_b = session_files(args.raw_root, args.day_b)
    labels_a, side_a = arena_labels.labels_from_dlc(tracking_a)
    labels_b, side_b = arena_labels.labels_from_dlc(tracking_b)
    if args.limit_frames:
        limit = args.limit_frames // 2 * 2
        labels_a, labels_b = labels_a[:limit], labels_b[:limit]
    write_frames(tiffs_a, [(0, len(labels_a), os.path.join(agent, "day_a", "frames.tif"))])
    n_frames_a = len(tifffile.TiffFile(os.path.join(agent, "day_a", "frames.tif")).pages)
    write_frames(
        tiffs_b,
        [
            (0, calibration_frames, os.path.join(agent, "day_b_calibration", "frames.tif")),
            (calibration_frames, len(labels_b), os.path.join(judge, "day_b_stream", "frames.tif")),
        ],
    )
    n_frames_b = sum(
        len(tifffile.TiffFile(path).pages)
        for path in (
            os.path.join(agent, "day_b_calibration", "frames.tif"),
            os.path.join(judge, "day_b_stream", "frames.tif"),
        )
    )
    assert n_frames_a == len(labels_a) and n_frames_b == len(labels_b), (n_frames_a, n_frames_b)
    assert calibration_frames < dev_end_frame < n_frames_b

    arena_labels.write_labels(labels_a, os.path.join(agent, "day_a", "tracking.csv"))
    arena_labels.write_labels(
        labels_b[:calibration_frames],
        os.path.join(agent, "day_b_calibration", "tracking.csv"),
    )
    stream_labels = labels_b[calibration_frames:]
    arena_labels.write_labels(stream_labels, os.path.join(judge, "day_b_stream", "tracking.csv"))

    stream_frames = n_frames_b - calibration_frames
    dev_frames = dev_end_frame - calibration_frames
    split = {
        "stream_frames": stream_frames,
        "dev_frames": dev_frames,
        "test_frames": stream_frames - dev_frames,
        "dev_scored_frames": int(stream_labels[:dev_frames, 6].sum()),
        "test_scored_frames": int(stream_labels[dev_frames:, 6].sum()),
    }
    with open(os.path.join(judge, "split.json"), "w") as handle:
        json.dump(split, handle, indent=1)

    date_a = datetime.date.fromisoformat(f"{args.day_a[:4]}-{args.day_a[4:6]}-{args.day_a[6:]}")
    date_b = datetime.date.fromisoformat(f"{args.day_b[:4]}-{args.day_b[4:6]}-{args.day_b[6:]}")
    pair = {
        "day_a": {
            "frames": n_frames_a,
            "minutes": round(n_frames_a / arena_labels.FRAME_RATE_HZ / 60, 2),
            "plane_depths_um": plane_depths(tiffs_a[0]),
            "box_side_cm": round(side_a, 2),
        },
        "day_b": {
            "frames": n_frames_b,
            "minutes": round(n_frames_b / arena_labels.FRAME_RATE_HZ / 60, 2),
            "plane_depths_um": plane_depths(tiffs_b[0]),
            "box_side_cm": round(side_b, 2),
            "calibration_frames": calibration_frames,
            "calibration_minutes": args.calibration_minutes,
            "stream_frames": stream_frames,
            "dev_frames": dev_frames,
            "test_frames": stream_frames - dev_frames,
        },
        "days_between": (date_b - date_a).days,
        "frame_rate_hz": arena_labels.FRAME_RATE_HZ,
        "frame_shape": [256, 256],
        "planes": 2,
    }
    with open(os.path.join(agent, "pair.json"), "w") as handle:
        json.dump(pair, handle, indent=1)

    files = sorted(
        os.path.relpath(os.path.join(folder, name), args.out)
        for folder, _, names in os.walk(args.out)
        for name in names
        if name != "sha256.txt"
    )
    with open(os.path.join(args.out, "sha256.txt"), "w") as handle:
        for relative in files:
            handle.write(f"{sha256(os.path.join(args.out, relative))}  {relative}\n")
    print(json.dumps({"pair": os.path.basename(args.out), **split}), flush=True)


if __name__ == "__main__":
    main()
