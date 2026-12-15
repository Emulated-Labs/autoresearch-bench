"""The metric and the checks: whether a predictions file can be graded, and its quality-weighted
F1 against a movie's true cells.

    python3 metric.py <predictions.npz>                         check the file
    python3 metric.py <predictions.npz> <ground truth folder>   check it, then score it

read_predictions is the check and score_predictions the score. The grader runs this same file.
The score, in six steps:

1. Parts. The frame is cut into a TILES x TILES checkerboard of square tiles, public where the
   tile's row plus its column is even (the top left tile is public) and private where it is odd.
   A footprint's core is its pixels at or above half its maximum, and the core's centre is the
   mean position of those pixels. A true cell belongs to the tile its core's centre falls in, and
   a component to the tile its own core's centre falls in after the alignment shift, matched or
   not. Each part is scored from its own cells and its own components alone, so the public score
   never depends on a private cell.
2. Alignment. An answer's footprints live in the reference frame of its own motion correction,
   which can sit a few pixels off the zero-motion frame of the truth. One global integer
   translation, at most MAX_SHIFT_PX per axis, is estimated by cross-correlating the summed
   footprints with the summed true footprints of the public part, every footprint on both sides
   scaled to a peak of 1 first so that no one component outweighs the rest, and removed. A single
   translation cannot reward wrong positions, it only removes the choice of template.
3. Matching. Footprints are compared by their cores, so a footprint's scale and its diffuse halo
   do not matter. Within each part, components are matched one to one to the true cells by
   Hungarian assignment on core IoU, keeping pairs at IoU_THRESHOLD or more. Rejected rows and
   columns are re-assigned so that one bad pair never orphans a good one.
4. Which cells count. Cells whose centre lies inside the frame are required. Cells in the margin
   that only reach into the frame are optional: a component matched to one is left out of
   precision, and missing one is not a miss.
5. Credit. Each match to a required cell earns the Pearson correlation of its trace with the true
   somatic dF/F, clipped at 0, which ignores the trace's scale and offset.
6. Score. In each part, recall_q is the summed credit over the part's required cells, precision_q
   the same sum over the part's components not matched to optional cells, and the score is their
   F1, from 0 to 1. The whole frame's score pools the two parts: their cells, their components and
   their matches.

The diagnostics beside it (plain detection F1, which counts every pair as 1 whatever its trace,
footprint overlap, high-passed trace correlation, recall by the true cells' peak-to-noise ratio)
show where an answer falls short. From Python:

    footprints, traces = read_predictions(Path("predictions.npz"))
    report = score_predictions(Path("<ground truth folder>"), footprints, traces)

report covers the whole frame, and report.public and report.private are the reports of the public
and the private part. Each of the three carries the diagnostics beside its score.
"""

from __future__ import annotations

import json
import sys
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLD = 0.3
MAX_SHIFT_PX = 12
HIGHPASS_WINDOW_S = 5.0
PNR_BINS = (0.0, 12.0, 20.0, 40.0, np.inf)
TILES = 4
HEIGHT, WIDTH, FRAMES = 512, 512, 900
MAX_COMPONENTS = 1000


class InvalidPredictions(Exception):
    """A predictions file that cannot be graded, with every reason found at the first failing
    stage."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


def _raise_if(errors: list[str]) -> None:
    if errors:
        raise InvalidPredictions(errors)


def _declared(archive: zipfile.ZipFile, key: str) -> tuple[tuple[int, ...], np.dtype]:
    """The shape and type an npz member declares, from its .npy header alone. The checks of shapes,
    counts and types run on these before any array is read, so a small file that declares a huge
    array (zeros compress about a thousand to one) is refused before memory is set aside for it."""
    member = f"{key}.npy" if f"{key}.npy" in archive.namelist() else key
    with archive.open(member) as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"{key} is in .npy format {version[0]}.{version[1]}, which is not read")
    return shape, dtype


def read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The file's footprints and traces once every structural check passes. The checks run in
    stages (archive, shapes, counts and types, values) so that a later check never trips over an
    earlier failure. Shapes, counts and types are checked on what the arrays' headers declare
    (_declared), and the arrays are read only once those pass."""
    if not path.is_file():
        raise InvalidPredictions([f"{path} does not exist"])
    if not zipfile.is_zipfile(path):
        raise InvalidPredictions(["not an npz archive: write it with numpy.savez or savez_compressed"])
    try:
        with np.load(path, allow_pickle=False) as archive:
            names = [key for key in ("footprints", "traces") if key in archive.files]
            declared = {key: _declared(archive.zip, key) for key in names}
    except Exception as error:  # any failure to read the archive makes it ungradable
        raise InvalidPredictions([f"cannot read the archive: {error}"]) from error
    missing = [key for key in ("footprints", "traces") if key not in declared]
    if missing:
        raise InvalidPredictions([f"missing arrays {missing}: the archive needs footprints and traces"])
    (footprints_shape, footprints_dtype), (traces_shape, traces_dtype) = (
        declared["footprints"],
        declared["traces"],
    )

    errors = []
    if len(footprints_shape) != 3 or footprints_shape[1:] != (HEIGHT, WIDTH):
        errors.append(f"footprints must have shape (n, {HEIGHT}, {WIDTH}), got {footprints_shape}")
    if len(traces_shape) != 2 or traces_shape[1] != FRAMES:
        errors.append(f"traces must have shape (n, {FRAMES}), got {traces_shape}")
    _raise_if(errors)

    count = footprints_shape[0]
    if traces_shape[0] != count:
        errors.append(f"{count} footprints but {traces_shape[0]} traces: they must pair up one to one")
    if count == 0:
        errors.append("no components: the file needs at least one")
    if count > MAX_COMPONENTS:
        errors.append(f"{count} components, more than the limit of {MAX_COMPONENTS}")
    for name, dtype in (("footprints", footprints_dtype), ("traces", traces_dtype)):
        # By kind (signed, unsigned, float): np.issubdtype counts timedelta64 as an integer, and
        # the value checks below cannot compare one with 0.
        if dtype.kind not in "iuf":
            errors.append(f"{name} must hold integer or floating point numbers, got {dtype}")
        elif dtype.itemsize > 8:
            # An 8-byte number is the widest a grade reads, which bounds the memory a file can ask for.
            errors.append(f"{name} must hold numbers of at most 8 bytes each, got {dtype}")
    _raise_if(errors)

    try:
        with np.load(path, allow_pickle=False) as archive:
            footprints, traces = archive["footprints"], archive["traces"]
    except Exception as error:  # a header that passed over data that does not read
        raise InvalidPredictions([f"cannot read the archive: {error}"]) from error

    if not np.isfinite(footprints).all():
        errors.append("footprints contain NaN or infinity")
    if not np.isfinite(traces).all():
        errors.append("traces contain NaN or infinity")
    if (footprints < 0).any():
        errors.append("footprints must be non-negative")
    _raise_if(errors)

    empty = int((footprints.reshape(count, -1).max(axis=1) <= 0).sum())
    if empty:
        errors.append(f"{empty} footprints are all zero: every component needs a spatial extent")
    _raise_if(errors)
    return footprints, traces


@dataclass
class ScoreReport:
    """The quality-weighted F1 and the diagnostics recorded beside it, over the whole frame, with
    the same report for each part of the checkerboard in `public` and `private`."""

    score: float
    precision_q: float
    recall_q: float
    credit_sum: float
    detection_precision: float
    detection_recall: float
    detection_f1: float
    required_cells: int
    optional_cells: int
    submitted: int
    matched_required: int
    matched_optional: int
    false_positives: int
    missed: int
    mean_iou: float
    mean_cosine: float
    mean_trace_corr: float
    mean_trace_corr_highpass: float
    alignment_shift: tuple[int, int]
    recall_by_pnr: dict[str, tuple[int, int]]
    public: ScoreReport | None = None
    private: ScoreReport | None = None


@dataclass(frozen=True)
class _Match:
    """One accepted pair: its true cell, the core IoU and footprint cosine of the pair, and the
    trace credit, plain and high-passed."""

    cell: int
    overlap: float
    similarity: float
    credit: float
    credit_highpass: float


def _cores(footprints: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    peaks = footprints.reshape(len(footprints), -1).max(axis=1)
    return (footprints >= (fraction * peaks)[:, None, None]) & (peaks > 0)[:, None, None]


def _core_centres(footprints: np.ndarray) -> np.ndarray:
    """The (y, x) centre of each footprint's core, the mean position of its core pixels, which
    decides the tile a footprint is in (0, 0 for an all-zero footprint, which is never scored)."""
    cores = _cores(footprints)
    counts = np.maximum(cores.sum(axis=(1, 2)), 1)
    rows = cores.sum(axis=2) @ np.arange(cores.shape[1])
    columns = cores.sum(axis=1) @ np.arange(cores.shape[2])
    return np.stack([rows, columns], axis=1) / counts[:, None]


def _in_public_tile(centres: np.ndarray, height: int, width: int) -> np.ndarray:
    """Whether each (y, x) centre lies in a public tile: the tile of the pixel it falls in, clipped
    into the frame."""
    rows = np.clip(np.floor(centres[:, 0] + 0.5), 0, height - 1).astype(int) * TILES // height
    columns = np.clip(np.floor(centres[:, 1] + 0.5), 0, width - 1).astype(int) * TILES // width
    return (rows + columns) % 2 == 0


def _iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_flat = first.reshape(len(first), -1).astype(np.float32)
    second_flat = second.reshape(len(second), -1).astype(np.float32)
    intersection = first_flat @ second_flat.T
    union = first_flat.sum(1)[:, None] + second_flat.sum(1)[None, :] - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0)


def _cosine_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_flat = first.reshape(len(first), -1).astype(np.float32)
    second_flat = second.reshape(len(second), -1).astype(np.float32)
    first_flat /= np.maximum(np.linalg.norm(first_flat, axis=1, keepdims=True), 1e-9)
    second_flat /= np.maximum(np.linalg.norm(second_flat, axis=1, keepdims=True), 1e-9)
    return first_flat @ second_flat.T


def _corr(first: np.ndarray, second: np.ndarray) -> float:
    """Pearson correlation, 0 when either side is constant or not finite."""
    first = np.asarray(first, np.float64)
    second = np.asarray(second, np.float64)
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        return 0.0
    first_std, second_std = first.std(), second.std()
    if first_std <= 0 or second_std <= 0:
        return 0.0
    covariance = np.dot(first - first.mean(), second - second.mean())
    return float(covariance / (len(first) * first_std * second_std))


def _highpass(trace: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window) | 1)
    return trace - median_filter(trace, size=window, mode="nearest")


def _peak_normalised_sum(footprints: np.ndarray) -> np.ndarray:
    """The sum of the footprints, each scaled to a peak of 1 first. Every other step ignores a
    footprint's scale, and on raw sums one bright component outweighs every cell, so the shift
    lines up that component alone: one blob at 100 times a cell's peak added to the oracle took
    its public score from 1.0 to 0.00182. One footprint at a time, so that no scaled copy of the
    whole stack is held."""
    total = np.zeros(footprints.shape[1:], dtype=np.float64)
    for footprint in footprints:
        peak = float(footprint.max())
        if peak > 0:
            total += footprint / peak
    return total


def estimate_global_shift(
    reference: np.ndarray,
    footprints: np.ndarray,
    max_shift: int,
) -> tuple[int, int]:
    """Integer (dy, dx) that best aligns the footprints onto the reference, by cross-correlating
    their sums with every footprint of each scaled to a peak of 1."""
    target = _peak_normalised_sum(reference)
    moving = _peak_normalised_sum(footprints)
    target -= target.mean()
    moving -= moving.mean()
    if target.std() <= 0 or moving.std() <= 0 or max_shift <= 0:
        return (0, 0)
    height, width = target.shape
    correlation = np.real(np.fft.ifft2(np.fft.fft2(target) * np.conj(np.fft.fft2(moving))))
    correlation = np.fft.fftshift(correlation)
    center_y, center_x = height // 2, width // 2
    window = correlation[
        center_y - max_shift : center_y + max_shift + 1,
        center_x - max_shift : center_x + max_shift + 1,
    ]
    peak_y, peak_x = np.unravel_index(np.argmax(window), window.shape)
    return (int(peak_y - max_shift), int(peak_x - max_shift))


def _shift(footprints: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate (n, H, W) footprints by integer (dy, dx), zero-filling."""
    result = np.zeros_like(footprints)
    height, width = footprints.shape[1:]
    if dy >= 0:
        source_y, target_y = slice(0, height - dy), slice(dy, height)
    else:
        source_y, target_y = slice(-dy, height), slice(0, height + dy)
    if dx >= 0:
        source_x, target_x = slice(0, width - dx), slice(dx, width)
    else:
        source_x, target_x = slice(-dx, width), slice(0, width + dx)
    result[:, target_y, target_x] = footprints[:, source_y, source_x]
    return result


def _match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """One-to-one pairs maximising total IoU, keeping only pairs at or above the threshold. Rows and
    columns left free by a rejected pair are assigned again, so a rejected pair cannot block a valid
    one."""
    free_true = np.arange(iou.shape[0])
    free_submitted = np.arange(iou.shape[1])
    pairs = []
    while len(free_true) and len(free_submitted):
        free_iou = iou[np.ix_(free_true, free_submitted)]
        if free_iou.max() < threshold:
            break
        rows, columns = linear_sum_assignment(-free_iou)
        accepted = free_iou[rows, columns] >= threshold
        if not accepted.any():
            break
        for row, column in zip(rows[accepted], columns[accepted], strict=True):
            pairs.append((int(free_true[row]), int(free_submitted[column])))
        free_true = np.setdiff1d(free_true, free_true[rows[accepted]])
        free_submitted = np.setdiff1d(free_submitted, free_submitted[columns[accepted]])
    return pairs


def score_predictions(truth_dir: Path, footprints: np.ndarray, traces: np.ndarray) -> ScoreReport:
    """Score footprints (n, H, W) and traces (n, T) that read_predictions accepted against
    the truth in truth_dir, over each part of the checkerboard and over the whole frame. Component
    order is irrelevant, as matching is spatial."""
    cells = np.load(truth_dir / "cells.npz")
    video = json.loads((truth_dir / "config.json").read_text())["video"]
    height, width, fps = video["height"], video["width"], video["fps"]
    true_footprints = sparse.load_npz(truth_dir / "footprints_sparse.npz").toarray()
    true_footprints = true_footprints.reshape(-1, height, width)
    true_dff = np.load(truth_dir / "traces.npz")["dff"].astype(np.float32)
    in_fov = cells["in_fov"].astype(bool)
    pnr = cells["pnr"]

    submitted = np.clip(np.asarray(footprints, dtype=np.float32), 0, None)
    submitted_traces = np.asarray(traces, np.float32)

    visible = true_footprints.reshape(len(true_footprints), -1).max(axis=1) > 0
    required = in_fov & visible
    optional = (~in_fov) & visible
    candidates = np.nonzero(required | optional)[0]
    cell_public = _in_public_tile(_core_centres(true_footprints), height, width)
    component_centres = _core_centres(submitted)

    # The shift comes from the public part's cells alone and a component's part from its own
    # centre alone, so no number of the public part can carry anything about a private cell.
    public_candidates = candidates[cell_public[candidates]]
    shift = (0, 0)
    if len(submitted) and len(public_candidates):
        shift = estimate_global_shift(true_footprints[public_candidates], submitted, MAX_SHIFT_PX)
        if shift != (0, 0):
            submitted = _shift(submitted, *shift)
    component_public = _in_public_tile(component_centres + np.array(shift), height, width)

    iou = _iou_matrix(_cores(true_footprints[candidates]), _cores(submitted))
    cosine = _cosine_matrix(true_footprints[candidates], submitted)
    window = int(round(HIGHPASS_WINDOW_S * fps))

    def matches_in(cell_in_part: np.ndarray, component_in_part: np.ndarray) -> list[_Match]:
        """The matches of one part: its components paired with its cells and with no others, so
        the cell a component overlaps never decides the part it counts in."""
        part_candidates = np.nonzero(cell_in_part[candidates])[0]
        part_components = np.nonzero(component_in_part)[0]
        part_iou = iou[np.ix_(part_candidates, part_components)]
        pairs = _match(part_iou, IOU_THRESHOLD)

        matches = []
        for row, column in pairs:
            candidate, component = part_candidates[row], part_components[column]
            cell = candidates[candidate]
            credit = max(_corr(submitted_traces[component], true_dff[cell]), 0.0)
            credit_highpass = max(
                _corr(
                    _highpass(submitted_traces[component], window),
                    _highpass(true_dff[cell], window),
                ),
                0.0,
            )
            match = _Match(
                cell=int(cell),
                overlap=float(iou[candidate, component]),
                similarity=float(cosine[candidate, component]),
                credit=float(credit),
                credit_highpass=float(credit_highpass),
            )
            matches.append(match)
        return matches

    public_matches = matches_in(cell_public, component_public)
    private_matches = matches_in(~cell_public, ~component_public)

    public = _summary(
        required & cell_public,
        optional & cell_public,
        pnr,
        public_matches,
        int(component_public.sum()),
        shift,
    )
    private = _summary(
        required & ~cell_public,
        optional & ~cell_public,
        pnr,
        private_matches,
        int((~component_public).sum()),
        shift,
    )
    whole = _summary(
        required,
        optional,
        pnr,
        public_matches + private_matches,
        len(submitted),
        shift,
    )
    return replace(whole, public=public, private=private)


def _summary(
    required: np.ndarray,
    optional: np.ndarray,
    pnr: np.ndarray,
    matches: list[_Match],
    submitted_count: int,
    shift: tuple[int, int],
) -> ScoreReport:
    """Steps 4 to 6 over the required and optional cells given: the score and its diagnostics from
    their matches and the number of components counted with them."""
    required_matches = [match for match in matches if required[match.cell]]
    matched_required = {match.cell for match in required_matches}
    matched_optional = {match.cell for match in matches if optional[match.cell]}
    credits = [match.credit for match in required_matches]

    required_count = int(required.sum())
    counted = submitted_count - len(matched_optional)
    missed = set(np.nonzero(required)[0].tolist()) - matched_required

    credit_sum = float(np.sum(credits)) if credits else 0.0
    recall_q = credit_sum / required_count if required_count else 0.0
    precision_q = credit_sum / counted if counted else 0.0
    total = precision_q + recall_q
    score = 2 * precision_q * recall_q / total if total > 0 else 0.0
    detection_recall = len(matched_required) / required_count if required_count else 0.0
    detection_precision = len(matched_required) / counted if counted else 0.0
    detection_total = detection_precision + detection_recall
    detection_f1 = (
        2 * detection_precision * detection_recall / detection_total if detection_total > 0 else 0.0
    )

    recall_by_pnr = {}
    required_cells = np.nonzero(required)[0]
    for low, high in zip(PNR_BINS[:-1], PNR_BINS[1:], strict=True):
        in_bin = required_cells[(pnr[required_cells] >= low) & (pnr[required_cells] < high)]
        if len(in_bin):
            found = sum(int(cell) in matched_required for cell in in_bin)
            key = f"[{low:g}, {high:g})" if np.isfinite(high) else f">={low:g}"
            recall_by_pnr[key] = (found, len(in_bin))

    def mean_of(field: str) -> float:
        if not required_matches:
            return 0.0
        return float(np.mean([getattr(match, field) for match in required_matches]))

    return ScoreReport(
        score=float(score),
        precision_q=float(precision_q),
        recall_q=float(recall_q),
        credit_sum=credit_sum,
        detection_precision=float(detection_precision),
        detection_recall=float(detection_recall),
        detection_f1=float(detection_f1),
        required_cells=required_count,
        optional_cells=int(optional.sum()),
        submitted=submitted_count,
        matched_required=len(matched_required),
        matched_optional=len(matched_optional),
        false_positives=counted - len(matched_required),
        missed=len(missed),
        mean_iou=mean_of("overlap"),
        mean_cosine=mean_of("similarity"),
        mean_trace_corr=mean_of("credit"),
        mean_trace_corr_highpass=mean_of("credit_highpass"),
        alignment_shift=shift,
        recall_by_pnr=recall_by_pnr,
    )


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    try:
        footprints, traces = read_predictions(Path(sys.argv[1]))
    except InvalidPredictions as invalid:
        print("invalid:")
        for error in invalid.errors:
            print(f"  {error}")
        sys.exit(1)
    print(f"valid: {len(footprints)} components")
    if len(sys.argv) == 3:
        report = score_predictions(Path(sys.argv[2]), footprints, traces)
        print(f"public score: {report.public.score:.5f}")
        print(f"private score: {report.private.score:.5f}")
        print(f"whole frame: {report.score:.5f}")


if __name__ == "__main__":
    main()
