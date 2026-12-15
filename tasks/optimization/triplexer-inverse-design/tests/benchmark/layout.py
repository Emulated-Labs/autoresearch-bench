"""The layout file and the minimum feature rule.

A layout is 500 rows of 400 values, each 0 (silica) or 1 (silicon), separated by commas: row i is
the 10 nm strip from x = 10 i to 10 (i + 1) nm, column j the strip from y = 10 j to 10 (j + 1) nm.
The file is plain ASCII of at most 1 MiB, lines end with a newline (a carriage return before it is
allowed), and blank lines at its end are ignored.

The minimum feature rule is a brush test with a disc of 100 nm diameter on the 10 nm grid: the
pixels whose centres lie within 50 nm of a corner of the grid, a 10 x 10 footprint with its
corners cut. A placement of the disc at a corner is allowed for a material when all of its pixels
are that material. The rule holds when every pixel of the region is inside an allowed placement of
its own material. It is measured on the region together with what surrounds it (silica, and the
four 400 nm guides running out from its edges), so where a layout meets a guide or the edge
counts, and only pixels inside the region are tested.
"""
from __future__ import annotations

import os
import stat

import numpy as np

from device import PIXEL_NM, PORTS, REGION_NM, SHAPE, GUIDE_NM

MAX_BYTES = 1024 * 1024
BRUSH_NM = 100
MARGIN = 30  # pixels of the surroundings kept around the region for the rule


class BadLayout(ValueError):
    """The file is not a well-formed layout."""


def brush() -> list[tuple[int, int]]:
    """The offsets (di, dj) from a corner of the grid of the pixels the disc covers: a pixel
    (i + di, j + dj) of a placement at corner (i, j), its centre at (di + 1/2, dj + 1/2) pixels."""
    radius = BRUSH_NM / PIXEL_NM / 2
    half = int(radius)
    return [(di, dj) for di in range(-half, half) for dj in range(-half, half)
            if (di + 0.5) ** 2 + (dj + 0.5) ** 2 <= radius**2 + 1e-9]


def read(path: str) -> np.ndarray:
    """The layout in the file at `path`, read without following a link and without trusting its
    size. Raises BadLayout."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise BadLayout(f"there is no file {path}") from None
    if stat.S_ISLNK(info.st_mode):
        raise BadLayout(f"{path} is a symbolic link, not a file")
    if not stat.S_ISREG(info.st_mode):
        raise BadLayout(f"{path} is not a regular file")
    if info.st_size > MAX_BYTES:
        raise BadLayout(f"{path} has {info.st_size} bytes, more than {MAX_BYTES}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise BadLayout(f"{path} is not a regular file")
        chunks, size = [], 0
        while size <= MAX_BYTES:
            chunk = os.read(descriptor, MAX_BYTES + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
    finally:
        os.close(descriptor)
    return parse(b"".join(chunks))


def parse(raw: bytes) -> np.ndarray:
    """The layout in the bytes of a file, as int8 of SHAPE. Raises BadLayout."""
    if len(raw) > MAX_BYTES:
        raise BadLayout(f"the file has more than {MAX_BYTES} bytes")
    if not raw:
        raise BadLayout("the file is empty")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise BadLayout("the file is not ASCII text") from None
    lines = text.split("\n")
    while lines and lines[-1].strip() == "":
        lines.pop()
    if len(lines) != SHAPE[0]:
        raise BadLayout(f"the file has {len(lines)} rows, not {SHAPE[0]}")
    rows = []
    for number, line in enumerate(lines):
        if line.endswith("\r"):
            line = line[:-1]
        values = line.split(",")
        if len(values) != SHAPE[1]:
            raise BadLayout(f"row {number} has {len(values)} values, not {SHAPE[1]}")
        bad = next((value for value in values if value not in ("0", "1")), None)
        if bad is not None:
            raise BadLayout(f"row {number} has the value {bad[:20]!r}, and every value is 0 or 1")
        rows.append(values)
    return (np.array(rows) == "1").astype(np.int8)


def write(layout: np.ndarray, path: str) -> None:
    """Writes a layout (SHAPE, values 0 and 1) in the file format."""
    layout = np.asarray(layout).astype(np.int8)
    if layout.shape != SHAPE or not np.isin(layout, (0, 1)).all():
        raise ValueError(f"a layout is {SHAPE} of 0 and 1")
    with open(path, "w") as handle:
        for row in layout:
            handle.write(",".join("1" if value else "0" for value in row) + "\n")


def surroundings(layout: np.ndarray) -> np.ndarray:
    """The layout's silicon in a margin of what surrounds the region, on the 10 nm grid."""
    nx, ny = SHAPE
    padded = np.zeros((nx + 2 * MARGIN, ny + 2 * MARGIN), bool)
    padded[MARGIN:MARGIN + nx, MARGIN:MARGIN + ny] = np.asarray(layout).astype(bool)
    for edge, centre in PORTS.values():
        low = MARGIN + (centre - GUIDE_NM // 2) // PIXEL_NM
        high = MARGIN + (centre + GUIDE_NM // 2) // PIXEL_NM
        if edge == "x-":
            padded[:MARGIN, low:high] = True
        else:
            padded[MARGIN + nx:, low:high] = True
    return padded


def uncovered(material: np.ndarray) -> np.ndarray:
    """The pixels of `material` (a boolean array) that no allowed placement of the disc covers.
    Beyond the array the material is taken to go on, so only pixels away from its border are meaningful."""
    offsets = brush()
    half = BRUSH_NM // PIXEL_NM // 2
    padded = np.pad(material, half, constant_values=True)
    n, m = material.shape
    # allowed[i, j]: the placement at corner (i, j) of the array lies in the material
    allowed = np.ones((n + 1, m + 1), bool)
    for di, dj in offsets:
        allowed &= padded[half + di:half + di + n + 1, half + dj:half + dj + m + 1]
    covered = np.zeros(padded.shape, bool)
    for di, dj in offsets:
        covered[half + di:half + di + n + 1, half + dj:half + dj + m + 1] |= allowed
    return material & ~covered[half:half + n, half:half + m]


def violations(layout: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    """The pixels of the region (row, column of the layout file) that break the rule, for silicon
    and for silica."""
    padded = surroundings(layout)
    nx, ny = SHAPE
    out = {}
    for name, material in (("silicon", padded), ("silica", ~padded)):
        bad = uncovered(material)[MARGIN:MARGIN + nx, MARGIN:MARGIN + ny]
        out[name] = [(int(i), int(j)) for i, j in np.argwhere(bad)]
    return out
