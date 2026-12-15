"""Head-position labels in a shared arena frame, so sessions recorded on different days (with the
camera moved between them) share one coordinate system.

DeepLabCut tracks the four box corners in every session. Their median positions over confident
frames define a homography from camera pixels to arena centimetres: origin at the bottom-left
corner, x along the bottom edge, y along the left edge. The head is the midpoint of the two ears.
Reliability, interpolation, smoothing and the moving mask are computed in arena centimetres.

Labels are one row per imaging frame: frame, t_s, head_x_cm, head_y_cm, speed_cm_s, reliable,
scored (reliable and moving faster than 2 cm/s).
"""
from __future__ import annotations

import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d

FRAME_RATE_HZ = 14.5
CM_PER_PIXEL = 0.08
MIN_LIKELIHOOD = 0.9
MAX_EAR_SEPARATION_CM = 4.0
MAX_HEAD_TO_TAIL_CM = 12.0
MAX_JUMP_CM_PER_S = 80.0
MOVING_SPEED_CM_PER_S = 2.0
POSITION_SMOOTHING_FRAMES = 2.0
SPEED_SMOOTHING_FRAMES = 4.0
CORNERS = ("bottom_left_corner", "bottom_right_corner", "top_right_corner", "top_left_corner")
COLUMNS = ("frame", "t_s", "head_x_cm", "head_y_cm", "speed_cm_s", "reliable", "scored")


def read_dlc(paths: list[str]) -> tuple[list[str], np.ndarray]:
    """Body-part names and the numeric table (frames x 3 * parts), segments in order."""
    names, tables = None, []
    for path in paths:
        with open(path) as handle:
            rows = list(csv.reader(handle))
        names = rows[1][1::3]
        tables.append(np.array([[float(value) for value in row[1:]] for row in rows[3:]]))
    return names, np.concatenate(tables)


def homography(names: list[str], table: np.ndarray) -> tuple[np.ndarray, float]:
    """Camera pixels to arena centimetres, and the box side in centimetres. The box is mapped to a
    square whose side is the mean of the four tracked edges."""
    corner_pixels = []
    for name in CORNERS:
        column = names.index(name)
        x, y, likelihood = table[:, 3 * column], table[:, 3 * column + 1], table[:, 3 * column + 2]
        confident = likelihood > MIN_LIKELIHOOD
        corner_pixels.append((np.median(x[confident]), np.median(y[confident])))
    corner_pixels = np.array(corner_pixels)

    edges = np.linalg.norm(np.roll(corner_pixels, -1, axis=0) - corner_pixels, axis=1)
    side_cm = float(edges.mean() * CM_PER_PIXEL)
    targets = np.array([[0, 0], [side_cm, 0], [side_cm, side_cm], [0, side_cm]], dtype=float)

    equations = []
    for (u, v), (x, y) in zip(corner_pixels, targets):
        equations.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        equations.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    _, _, vt = np.linalg.svd(np.array(equations))
    matrix = vt[-1].reshape(3, 3)
    return matrix / matrix[2, 2], side_cm


def to_arena(matrix: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.c_[x, y, np.ones(len(x))] @ matrix.T
    return points[:, :2] / points[:, 2:3]


def labels_from_dlc(paths: list[str]) -> tuple[np.ndarray, float]:
    """Per-frame labels (columns as COLUMNS) and the box side in centimetres."""
    names, table = read_dlc(paths)
    matrix, side_cm = homography(names, table)

    def part(name: str) -> tuple[np.ndarray, np.ndarray]:
        column = names.index(name)
        arena = to_arena(matrix, table[:, 3 * column], table[:, 3 * column + 1])
        return arena, table[:, 3 * column + 2]

    left, left_likelihood = part("left_ear")
    right, right_likelihood = part("right_ear")
    tail, tail_likelihood = part("tail_base")
    head = (left + right) / 2

    ear_separation = np.linalg.norm(left - right, axis=1)
    head_to_tail = np.linalg.norm(head - tail, axis=1)
    step = np.linalg.norm(np.diff(head, axis=0), axis=1) * FRAME_RATE_HZ
    jump = np.r_[False, step > MAX_JUMP_CM_PER_S]
    reliable = (
        (left_likelihood > MIN_LIKELIHOOD)
        & (right_likelihood > MIN_LIKELIHOOD)
        & (ear_separation < MAX_EAR_SEPARATION_CM)
        & ~((tail_likelihood > MIN_LIKELIHOOD) & (head_to_tail > MAX_HEAD_TO_TAIL_CM))
        & ~(jump | np.roll(jump, -1))
    )

    frame_index = np.arange(len(table))
    good = np.flatnonzero(reliable)
    interpolated = np.c_[
        np.interp(frame_index, good, head[good, 0]),
        np.interp(frame_index, good, head[good, 1]),
    ]
    position = gaussian_filter1d(interpolated, POSITION_SMOOTHING_FRAMES, axis=0)
    step = np.linalg.norm(np.diff(position, axis=0), axis=1) * FRAME_RATE_HZ
    speed = gaussian_filter1d(np.r_[0.0, step], SPEED_SMOOTHING_FRAMES)
    scored = reliable & (speed > MOVING_SPEED_CM_PER_S)

    times = frame_index / FRAME_RATE_HZ
    labels = np.c_[frame_index, times, position, speed, reliable, scored]
    return labels, side_cm


def write_labels(labels: np.ndarray, path: str) -> None:
    """Write rows of `labels` (a contiguous slice of a session), renumbering frames and times from
    0 so each file starts at its own first frame."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row_index, row in enumerate(labels):
            writer.writerow([
                row_index,
                f"{row_index / FRAME_RATE_HZ:.4f}",
                f"{row[2]:.3f}",
                f"{row[3]:.3f}",
                f"{row[4]:.3f}",
                int(row[5]),
                int(row[6]),
            ])


def read_labels(path: str) -> np.ndarray:
    """Labels written by write_labels, as a float array with columns COLUMNS."""
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
