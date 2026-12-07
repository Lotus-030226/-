"""Reads and rasterizes Sunnybrook Cardiac MR contours. The code checks the DICOM pipeline only.

Contour files hold one "x y" pair per line (pixel units, x = column, y = row, half-pixel steps).
File names look like IM-0001-0048-icontour-manual.txt.
- The number is the image number of the short-axis series.
- "i" is the endocardium. "o" is the epicardium.
- "p1" and "p2" are papillary muscles. The code ignores them.

The arrays follow the project convention array[i, j] with i = x, j = y.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

CONTOUR_NAME_RE = re.compile(r"^IM-\d{4}-(\d{4})-(i|o)contour-manual\.txt$")
ORIGINAL_ID_RE = re.compile(r"^(SC-[A-Z]+(?:-[A-Z]+)?)-(\d+)$")
LV_LABEL, MYO_LABEL = 3, 2


def parse_contour_text(text: str) -> np.ndarray:
    """Parses contour text into an (n, 2) float array of (x, y) points."""
    pts = [tuple(float(v) for v in line.split()[:2]) for line in text.splitlines() if line.strip()]
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError("A contour needs at least three finite (x, y) points")
    return arr


def parse_contour_name(name: str) -> tuple[int, str] | None:
    """Returns (image number, 'i' or 'o') for an endo or epi contour file name, else None."""
    m = CONTOUR_NAME_RE.match(name)
    return (int(m.group(1)), m.group(2)) if m else None


def contour_folder_name(original_id: str) -> str:
    """Maps an OriginalID such as SC-HF-I-1 to the contour folder name SC-HF-I-01."""
    m = ORIGINAL_ID_RE.match(original_id.strip())
    if not m:
        raise ValueError(f"Unexpected Sunnybrook original id: {original_id!r}")
    return f"{m.group(1)}-{int(m.group(2)):02d}"


def rasterize_polygon(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Returns a bool mask [i, j] of the pixels whose centers lie inside the polygon."""
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    centers = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
    inside = MplPath(points).contains_points(centers, radius=0.0)
    return inside.reshape(shape)


def rasterize_labels(
    endo: np.ndarray | None,
    epi: np.ndarray | None,
    shape: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Returns (LV cavity mask, myocardium mask). Myocardium is epi minus endo. Returns None if a contour is missing."""
    cavity = rasterize_polygon(endo, shape) if endo is not None else None
    myo = None
    if endo is not None and epi is not None:
        myo = rasterize_polygon(epi, shape) & ~cavity
    return cavity, myo


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    """Returns the Dice of two bool masks. Returns None if both are empty."""
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total
