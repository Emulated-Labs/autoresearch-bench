#!/usr/bin/env python3
"""The metric and the predictions checks, the exact code a grade runs.

`score_images(ids, gt, pred, dims)` is the streaming equivalent of
`iou_map` (numerically identical): gt/pred map
image id -> list of RLE strings, dims maps id -> (height, width). It
counts matches from the pairs of cells that overlap (match_counts), so a
grade's time grows with the images' pixels and the file's runs, not with
predicted cells times true cells.
`validate_submission(path, dims)` is the structural check a grade applies
to predictions.csv before it scores it. It refuses a file larger than
MAX_FILE_BYTES, which no set of predictions for these images needs, and
one whose rows for an image paint more than MAX_COVERAGE times its pixels.

RLE format: space-separated `start length` pairs, pixels 1-indexed,
column-major (top-to-bottom then left-to-right).
"""
import csv
import os
import struct
from collections import defaultdict

import numpy as np

MAX_FILE_BYTES = 100 * 1024 * 1024  # the largest predictions.csv a grade reads
# The most pixels one image's rows may paint (the total length of their runs), as a multiple of
# the image's own pixels. A grade paints every run (rasterize), so this bounds its time; the true
# cells paint at most 0.6 times an image's pixels (0.50 in the test images, 0.59 in training).
MAX_COVERAGE = 50


def compute_iou(pred, actual):
    """
    Computes the IoU for instance labels and predictions.

    Args:
        actual (np.ndarray): Actual mask.
        pred (np.ndarray): Predicted mask.

    Returns:
        np.ndarray: IoU matrix, of size true_objects x pred_objects.

    """
    pred_objects = len(np.unique(pred))
    true_objects = len(np.unique(actual))

    # Compute intersection between all objects
    intersection = np.histogram2d(
        pred.flatten(), actual.flatten(),
        bins = (pred_objects, true_objects)

    )[0]

    # Compute areas (needed for finding the union between all objects)
    area_pred = np.histogram(pred,   bins = pred_objects)[0]
    area_true = np.histogram(actual, bins = true_objects)[0]

    area_pred = np.expand_dims(area_pred, -1)
    area_true = np.expand_dims(area_true, 0)

    # Compute union
    union = area_pred + area_true - intersection

    # exclude background
    intersection = intersection[1:, 1:]
    union        = union[1:, 1:]

    union[union == 0] = 1e-9

    iou = intersection / union

    return iou


def precision_at(threshold, iou):
    matches = iou > threshold

    true_positives  = np.sum(matches, axis = 1) >= 1  # Correct
    false_positives = np.sum(matches, axis = 1) == 0  # Extra
    false_negatives = np.sum(matches, axis = 0) == 0  # Missed

    tp, fp, fn = (
        np.sum(true_positives),
        np.sum(false_positives),
        np.sum(false_negatives)
    )

    return tp, fp, fn


def iou_map(preds, actuals, verbose = 0):
    """
    Computes the metric.

    Masks contain the segmented pixels where each object has one value associated,
    and 0 is the background.

    Args:
        preds (list of masks): Predictions.
        actuals (list of masks): Ground truths.
        verbose (int, optional): Whether to print infos. Defaults to 0.

    Returns:
        float: mAP.

    """
    ious = [compute_iou(pred, actual) for pred, actual in zip(preds, actuals)]

    if verbose:
        print("Thresh\tTP\tFP\tFN\tPrec.")

    prec = []
    for t in np.arange(0.5, 1.0, 0.05):
        tps, fps, fns = 0, 0, 0
        for iou in ious:
            tp, fp, fn = precision_at(t, iou)
            tps += tp
            fps += fp
            fns += fn

        p = tps / (tps + fps + fns)
        prec.append(p)

        if verbose:
            print("{:1.3f}\t{}\t{}\t{}\t{:1.3f}".format(t, tps, fps, fns, p))

    if verbose:
        print("AP\t-\t-\t-\t{:1.3f}".format(np.mean(prec)))

    return np.mean(prec)


def rle_encode(mask):
    pixels = mask.flatten(order="F")
    pad = np.concatenate([[0], pixels, [0]])
    runs = np.where(pad[1:] != pad[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def rle_decode(rle, h, w):
    mask = np.zeros(h * w, dtype=bool)
    s = rle.split()
    for start, length in zip(map(int, s[0::2]), map(int, s[1::2])):
        mask[start - 1 : start - 1 + length] = True
    return mask.reshape((h, w), order="F")


def rasterize(rles, h, w):
    """RLE list -> consecutive-integer label image. Instances with more RLE
    runs are painted first, so an overlapping pixel goes to the instance with
    fewer runs, or to the later one in the list when the counts are equal.
    Each instance's runs are painted straight into the image (the pixels
    rle_decode would set), so the cost is the runs' total length rather than
    a whole-image mask per instance."""
    order = sorted(range(len(rles)), key=lambda i: -len(rles[i].split()))
    flat = np.zeros(h * w, dtype=np.int32)  # column-major, as the runs count pixels
    for next_id, i in enumerate(order, start=1):
        s = rles[i].split()
        for start, length in zip(map(int, s[0::2]), map(int, s[1::2])):
            flat[start - 1 : start - 1 + length] = next_id
    lab = flat.reshape((h, w), order="F")
    vals = np.unique(lab)
    remap = np.zeros(vals.max() + 1, dtype=np.int32)
    remap[vals] = np.arange(len(vals))
    return remap[lab]


THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def match_counts(pred, actual):
    """(tp, fp, fn) at each of THRESHOLDS for one image's label images (from
    rasterize: labels 0 to max, 0 the background), exactly what precision_at
    counts on compute_iou's matrix. Only cells that overlap have an IoU above
    0, and every threshold is at least 0.5, so only the overlapping pairs are
    looked at: the cost grows with the image's pixels, where the matrix's
    grows with predicted cells times true cells."""
    pred = pred.ravel().astype(np.int64)
    actual = actual.ravel().astype(np.int64)
    pred_objects = int(pred.max())
    true_objects = int(actual.max())
    area_pred = np.bincount(pred, minlength=pred_objects + 1)
    area_true = np.bincount(actual, minlength=true_objects + 1)

    both = (pred > 0) & (actual > 0)
    keys, intersection = np.unique(
        pred[both] * (true_objects + 1) + actual[both], return_counts=True
    )
    p, a = np.divmod(keys, true_objects + 1)
    iou = intersection / (area_pred[p] + area_true[a] - intersection)

    counts = []
    for t in THRESHOLDS:
        matched = iou > t
        tp = len(np.unique(p[matched]))
        fn = true_objects - len(np.unique(a[matched]))
        counts.append((tp, pred_objects - tp, fn))
    return counts


def score_images(ids, gt, pred, dims):
    """Streaming equivalent of iou_map over the given image ids, numerically
    identical, with each image's matches counted by match_counts."""
    totals = np.zeros((len(THRESHOLDS), 3), dtype=np.int64)
    for iid in ids:
        h, w = dims[iid]
        a = rasterize(gt[iid], h, w)
        p = rasterize(pred.get(iid, []), h, w)
        totals += np.array(match_counts(p, a), dtype=np.int64)
    prec = []
    for tps, fps, fns in totals.tolist():
        denom = tps + fps + fns
        prec.append(tps / denom if denom else 0.0)
    return float(np.mean(prec))


# ---------------- data access ----------------

def load_labels(path):
    """labels/solution csv -> (gt: id->[rle], dims: id->(h,w), group: id->g)."""
    gt, dims, group = defaultdict(list), {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            gt[r["id"]].append(r["annotation"])
            dims[r["id"]] = (int(r["height"]), int(r["width"]))
            group[r["id"]] = r["group"]
    return gt, dims, group


def png_dims(path):
    """(height, width) from a PNG header, no imaging libs needed."""
    with open(path, "rb") as f:
        head = f.read(26)
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", path
    w, h = struct.unpack(">II", head[16:24])
    return (h, w)


def expected_ids_and_dims(data_dir):
    """All gradable ids with dims, read from the test images themselves."""
    from pathlib import Path
    data_dir = Path(data_dir)
    return {p.stem: png_dims(p)
            for p in sorted((data_dir / "test" / "data").glob("*.png"))}


def validate_submission(path, dims):
    """Structural checks over the whole file. Returns (pred, errors).
    pred: id -> [rle]; errors: list of strings (empty means valid)."""
    errors = []
    pred = defaultdict(list)
    seen = set()
    painted = defaultdict(int)  # each image's pixels painted by its rows, overlaps counted again
    size = os.path.getsize(path)
    if size > MAX_FILE_BYTES:
        return {}, [f"the file is {size:,} bytes, more than the {MAX_FILE_BYTES:,} allowed"]
    # Read as UTF-8 whatever the locale, with room for a field as long as the whole file, so that
    # a file that is not UTF-8 text is refused with its reason instead of raising.
    csv.field_size_limit(MAX_FILE_BYTES)
    with open(path, newline="", encoding="utf-8") as f:
        rdr = csv.reader(f)
        try:
            header = next(rdr)
        except StopIteration:
            return {}, ["empty file"]
        except (UnicodeDecodeError, csv.Error) as error:
            return {}, [f"the file cannot be read as UTF-8 CSV text: {error}"]
        if header[:2] != ["id", "predicted"]:
            # Cut, since a field may now be as long as the file.
            return {}, [f"header must be id,predicted (got {str(header[:2])[:80]})"]
        try:
            for ln, row in enumerate(rdr, start=2):
                if not row or not row[0]:
                    continue
                iid = row[0]
                rle = (row[1] if len(row) > 1 else "").strip()
                if iid not in dims:
                    errors.append(f"line {ln}: unknown id {iid[:80]}")
                    continue
                seen.add(iid)
                if not rle:
                    continue
                toks = rle.split()
                if len(toks) % 2:
                    errors.append(f"line {ln}: odd RLE token count")
                    continue
                try:
                    nums = [int(t) for t in toks]
                except ValueError:
                    errors.append(f"line {ln}: non-integer RLE token")
                    continue
                h, w = dims[iid]
                ok = True
                for s, l in zip(nums[0::2], nums[1::2]):
                    if s < 1 or l < 1 or s - 1 + l > h * w:
                        errors.append(f"line {ln}: RLE run out of bounds for {iid} ({h}x{w})")
                        ok = False
                        break
                if ok:
                    pred[iid].append(rle)
                    painted[iid] += sum(nums[1::2])
                if len(errors) >= 20:
                    errors.append("... (more errors suppressed)")
                    return dict(pred), errors
        except (UnicodeDecodeError, csv.Error) as error:
            return {}, [f"the file cannot be read as UTF-8 CSV text: {error}"]
    for iid, pixels in sorted(painted.items()):
        h, w = dims[iid]
        if pixels > MAX_COVERAGE * h * w:
            errors.append(
                f"{iid}: its rows paint {pixels:,} pixels in all, more than {MAX_COVERAGE} "
                f"times its {h * w:,}"
            )
    missing = sorted(set(dims) - seen)
    if missing:
        errors.append(f"{len(missing)} expected ids missing (first: {missing[0]}); "
                      "every test id needs a row (an empty predicted is allowed)")
    return dict(pred), errors
