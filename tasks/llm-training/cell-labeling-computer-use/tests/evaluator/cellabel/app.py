"""Headless, command-driven cell outline labeling app.

There is no GUI: the app holds an image, a viewport and the outlines drawn so far, accepts text
commands, and renders screenshots. An agent sees only the screenshot and emits one command per step.

Commands (screen coordinates are integer pixels of the screenshot, origin top-left):
  click X Y     add a point to the draft outline at screen pixel (X, Y)
  close         commit the draft (>= 3 points) as a closed smooth region of the current cell
  new_cell      start a new cell id (a cell may have several regions, e.g. when another cell cuts it)
  zoom Z [X Y]  set the zoom level (screen px per image px), snapped to 0.125 ... 8. With a focus
                point, screen pixel (X, Y) becomes the new viewport center; otherwise the center is kept
  zoom_in / zoom_out
  pan DX DY     move the viewport right by DX and down by DY screen pixels (the view may run past the
                image border, shown dark; the center stays inside the image)
  undo          drop the last draft point, or the last committed region if the draft is empty
  done          finish the image

Coordinates: see geometry.py. Screen pixel (sx, sy) shows image coordinate
x = ox + (sx + 0.5) / zoom, where (ox, oy) is the viewport origin.
"""
from __future__ import annotations

import colorsys
import json
from typing import Any

import cv2
import numpy as np

from .geometry import rasterize, smooth_closed

ZOOMS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
BG = 40                     # gray value outside the image
DRAFT_COLOR = (80, 230, 255)
FILL_ALPHA = 0.22


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize any single-channel image to uint8 with a robust percentile stretch."""
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.dtype == np.uint8:
        return image
    img = image.astype(float)
    lo, hi = np.percentile(img, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def cell_color(cell_id: int) -> tuple[int, int, int]:
    h = (cell_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def parse_action(text: str) -> dict[str, Any]:
    parts = text.strip().split()
    if not parts:
        raise ValueError("empty command")
    op, args = parts[0].lower(), parts[1:]
    if op == "click" and len(args) == 2:
        return {"type": "click", "x": int(round(float(args[0]))), "y": int(round(float(args[1])))}
    if op == "pan" and len(args) == 2:
        return {"type": "pan", "dx": int(round(float(args[0]))), "dy": int(round(float(args[1])))}
    if op == "zoom" and len(args) in (1, 3):
        a = {"type": "zoom", "level": float(args[0])}
        if len(args) == 3:
            a["x"], a["y"] = int(round(float(args[1]))), int(round(float(args[2])))
        return a
    if op in ("close", "new_cell", "zoom_in", "zoom_out", "undo", "done") and not args:
        return {"type": op}
    raise ValueError(f"bad command: {text!r}")


def format_action(a: dict[str, Any]) -> str:
    t = a["type"]
    if t == "click":
        return f"click {a['x']} {a['y']}"
    if t == "pan":
        return f"pan {a['dx']} {a['dy']}"
    if t == "zoom":
        z = a["level"]
        s = f"zoom {int(z) if float(z).is_integer() else z}"
        return s + (f" {a['x']} {a['y']}" if "x" in a else "")
    return t


class LabelApp:
    def __init__(self, image: np.ndarray, screen: int = 512, status_h: int = 28):
        self.gray = to_uint8(image)
        self.H, self.W = self.gray.shape
        self.S = int(screen)
        self.status_h = int(status_h)
        self.zoom = self.fit_zoom()
        self.cx, self.cy = self.W / 2.0, self.H / 2.0
        self.cells: dict[int, list[np.ndarray]] = {}   # cell id -> list of regions (K, 2) image coords
        self.cell_id = 1
        self.draft: list[tuple[float, float]] = []
        self.done = False
        self.history: list[str] = []
        self.message = ""
        self._clamp()

    @classmethod
    def from_file(cls, path: str, **kw) -> "LabelApp":
        if path.lower().endswith((".tif", ".tiff")):
            import tifffile
            img = tifffile.imread(path)
        else:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(path)
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cls(img, **kw)

    # ---------------------------------------------------------------- viewport
    def fit_zoom(self) -> float:
        z = ZOOMS[0]
        for cand in ZOOMS:
            if self.W * cand <= self.S and self.H * cand <= self.S:
                z = cand
        return z

    def _clamp(self):
        """The view may extend past the image (dark beyond the border) but its center stays inside the
        image, so any image point can be brought to the screen center. An image smaller than the
        viewport is simply centered."""
        half = self.S / (2.0 * self.zoom)
        self.cx = self.W / 2.0 if self.W <= 2 * half else float(np.clip(self.cx, 0.0, self.W))
        self.cy = self.H / 2.0 if self.H <= 2 * half else float(np.clip(self.cy, 0.0, self.H))

    def origin(self) -> tuple[float, float]:
        half = self.S / (2.0 * self.zoom)
        return self.cx - half, self.cy - half

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.origin()
        return (x - ox) * self.zoom - 0.5, (y - oy) * self.zoom - 0.5

    def to_image(self, sx: float, sy: float) -> tuple[float, float]:
        ox, oy = self.origin()
        return ox + (sx + 0.5) / self.zoom, oy + (sy + 0.5) / self.zoom

    def visible(self, x: float, y: float, margin: float = 0.0) -> bool:
        sx, sy = self.to_screen(x, y)
        return margin <= sx < self.S - margin and margin <= sy < self.S - margin

    def view(self) -> dict[str, float]:
        ox, oy = self.origin()
        return {"zoom": self.zoom, "x0": round(ox, 3), "y0": round(oy, 3),
                "x1": round(ox + self.S / self.zoom, 3), "y1": round(oy + self.S / self.zoom, 3)}

    # ---------------------------------------------------------------- commands
    def apply(self, action: str | dict[str, Any]) -> str:
        """Apply one command (text or dict). Invalid commands are ignored with a message. Returns the message."""
        a = parse_action(action) if isinstance(action, str) else action
        self.message = ""
        if self.done:
            self.message = "already done"
            return self.message
        t = a["type"]
        if t == "click":
            self.click(a["x"], a["y"])
        elif t == "close":
            self.close()
        elif t == "new_cell":
            self.new_cell()
        elif t == "zoom":
            self.set_zoom(a["level"], a.get("x"), a.get("y"))
        elif t == "zoom_in":
            self.set_zoom(self.zoom * 2)
        elif t == "zoom_out":
            self.set_zoom(self.zoom / 2)
        elif t == "pan":
            self.pan(a["dx"], a["dy"])
        elif t == "undo":
            self.undo()
        elif t == "done":
            self.done = True
        self.history.append(format_action(a))
        return self.message

    def click(self, sx: int, sy: int):
        sx = int(np.clip(sx, 0, self.S - 1))
        sy = int(np.clip(sy, 0, self.S - 1))
        p = self.to_image(sx, sy)
        if self.draft and abs(p[0] - self.draft[-1][0]) < 1e-9 and abs(p[1] - self.draft[-1][1]) < 1e-9:
            self.message = "same point as the last click"
            return
        self.draft.append(p)

    def close(self):
        if len(self.draft) < 3:
            self.message = "need at least 3 points"
            return
        self.cells.setdefault(self.cell_id, []).append(np.array(self.draft, dtype=float))
        self.draft = []

    def new_cell(self):
        if self.draft:
            self.message = "close or undo the draft first"
            return
        if self.cell_id not in self.cells:
            self.message = "current cell has no regions yet"
            return
        self.cell_id = max(self.cells) + 1

    def set_zoom(self, level: float, sx: int | None = None, sy: int | None = None):
        if sx is not None and sy is not None:
            self.cx, self.cy = self.to_image(int(np.clip(sx, 0, self.S - 1)), int(np.clip(sy, 0, self.S - 1)))
        self.zoom = min(ZOOMS, key=lambda z: abs(np.log(z) - np.log(max(level, 1e-6))))
        self._clamp()

    def pan_moves(self, dx: int, dy: int) -> bool:
        """Whether `pan dx dy` would change the viewport (it may not, against the image border)."""
        cx, cy = self.cx, self.cy
        self.cx += dx / self.zoom
        self.cy += dy / self.zoom
        self._clamp()
        moved = (self.cx, self.cy) != (cx, cy)
        self.cx, self.cy = cx, cy
        return moved

    def pan(self, dx: int, dy: int):
        self.cx += dx / self.zoom
        self.cy += dy / self.zoom
        self._clamp()

    def undo(self):
        if self.draft:
            self.draft.pop()
            return
        if not self.cells:
            self.message = "nothing to undo"
            return
        last = max(self.cells)
        self.cells[last].pop()
        if not self.cells[last]:
            del self.cells[last]
        self.cell_id = last

    # ---------------------------------------------------------------- output
    def screenshot(self) -> np.ndarray:
        """RGB uint8 array of shape (S + status_h, S, 3)."""
        S, z = self.S, self.zoom
        ox, oy = self.origin()
        M = np.array([[1.0 / z, 0.0, ox + 0.5 / z - 0.5], [0.0, 1.0 / z, oy + 0.5 / z - 0.5]])
        interp = cv2.INTER_NEAREST if z >= 1 else cv2.INTER_LINEAR
        base = cv2.warpAffine(self.gray, M, (S, S), flags=interp | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        rgb = np.dstack([base] * 3)
        SH = 4
        f = 1 << SH

        def spts(points):
            pts = np.array([self.to_screen(x, y) for x, y in points], dtype=float)
            return np.round(pts * f).astype(np.int32).reshape(-1, 1, 2)

        if self.cells:
            fill = rgb.copy()
            for cid, regions in self.cells.items():
                col = cell_color(cid)
                for reg in regions:
                    curve = spts(smooth_closed(reg))
                    cv2.fillPoly(fill, [curve], col, lineType=cv2.LINE_AA, shift=SH)
            rgb = cv2.addWeighted(rgb, 1 - FILL_ALPHA, fill, FILL_ALPHA, 0)
            for cid, regions in self.cells.items():
                col = cell_color(cid)
                for reg in regions:
                    cv2.polylines(rgb, [spts(smooth_closed(reg))], True, col, 1, cv2.LINE_AA, shift=SH)
        if self.draft:
            pts = spts(self.draft)
            if len(self.draft) > 1:
                cv2.polylines(rgb, [pts], False, DRAFT_COLOR, 2, cv2.LINE_AA, shift=SH)
            for i, p in enumerate(pts[:, 0, :]):
                c = tuple(int(v) for v in p)
                cv2.circle(rgb, c, 5 * f, (0, 0, 0), -1, cv2.LINE_AA, shift=SH)          # dark rim for contrast
                cv2.circle(rgb, c, 4 * f, (255, 255, 255) if i == 0 else DRAFT_COLOR, -1, cv2.LINE_AA, shift=SH)
            # the last point is where the trace continues from: mark it
            cv2.circle(rgb, tuple(int(v) for v in pts[-1, 0, :]), 7 * f, DRAFT_COLOR, 1, cv2.LINE_AA, shift=SH)
        strip = np.full((self.status_h, S, 3), 24, np.uint8)
        v = self.view()
        # the zoom level is the state the agent most needs to read: big, first, with its own color
        cv2.putText(strip, f"{z:g}x", (6, self.status_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 255), 2, cv2.LINE_AA)
        text = (f"view {v['x0']:.0f}-{v['x1']:.0f}, {v['y0']:.0f}-{v['y1']:.0f}   cell {self.cell_id}   "
                f"regions {sum(len(r) for r in self.cells.values())}   draft {len(self.draft)}")
        if self.done:
            text += "   DONE"
        cv2.putText(strip, text, (52, self.status_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        if self.message:
            # an ignored command (no-op) must change what the agent sees, or it repeats it forever
            (w, _), _ = cv2.getTextSize(self.message, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(strip, (S - w - 12, 2), (S - 2, self.status_h - 2), (60, 30, 30), -1)
            cv2.putText(strip, self.message, (S - w - 7, self.status_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 120, 255), 1, cv2.LINE_AA)
        return np.vstack([rgb, strip])

    def save_screenshot(self, path: str):
        cv2.imwrite(path, cv2.cvtColor(self.screenshot(), cv2.COLOR_RGB2BGR))

    def labels(self) -> np.ndarray:
        """Instance label image (uint16) of the committed regions; later cells overwrite earlier ones."""
        out = np.zeros((self.H, self.W), dtype=np.uint16)
        for cid in sorted(self.cells):
            for reg in self.cells[cid]:
                out[rasterize(reg, (self.H, self.W))] = cid
        return out

    def state(self) -> dict[str, Any]:
        return {"width": self.W, "height": self.H, "screen": self.S, "view": self.view(), "cell_id": self.cell_id,
                "done": self.done, "draft": [list(map(float, p)) for p in self.draft],
                "cells": {str(cid): [reg.round(3).tolist() for reg in regs] for cid, regs in self.cells.items()}}

    def to_json(self) -> str:
        return json.dumps(self.state())
