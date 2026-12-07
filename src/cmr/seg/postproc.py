"""Opt-in inference post-processing: 3D largest component, through-plane smoothing, flip TTA."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import ndimage

STRUCTURE_26 = np.ones((3, 3, 3), dtype=bool)


def largest_component_3d(labels: np.ndarray, classes: Sequence[int] = (1, 2, 3)) -> np.ndarray:
    """Keeps the largest 26-connected 3D component of each listed class. Holes stay unfilled."""
    arr = np.asarray(labels)
    if arr.ndim != 3:
        raise ValueError(f"labels must be 3D, got shape {arr.shape}")
    out = arr.copy()
    for c in classes:
        mask = arr == c
        parts, count = ndimage.label(mask, structure=STRUCTURE_26)
        if count <= 1:
            continue
        sizes = np.bincount(parts.ravel())
        keep = int(np.argmax(sizes[1:])) + 1
        out[mask & (parts != keep)] = 0
    return out


def smooth_probs_through_plane(probs: np.ndarray, weight: float) -> np.ndarray:
    """Blends each slice with its neighbours along the last axis, then renormalises over classes.

    probs has shape (C, H, W, K). Interior slices use (1 - 2w, w, w). Edge slices use
    (1 - w) for the centre and w for the single neighbour.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 4:
        raise ValueError(f"probs must have shape (C, H, W, K), got {p.shape}")
    if not (0.0 <= weight < 0.5):
        raise ValueError(f"weight must be in [0, 0.5), got {weight}")
    w = np.float32(weight)
    k = p.shape[3]
    if k == 1 or weight == 0.0:
        return p.copy()
    out = np.empty_like(p)
    out[..., 1:-1] = (1 - 2 * w) * p[..., 1:-1] + w * p[..., :-2] + w * p[..., 2:]
    out[..., 0] = (1 - w) * p[..., 0] + w * p[..., 1]
    out[..., -1] = (1 - w) * p[..., -1] + w * p[..., -2]
    total = out.sum(axis=0, keepdims=True)
    return out / np.where(total > 0, total, 1.0)


def tta_average(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    flips: Sequence[tuple[int, ...]],
) -> np.ndarray:
    """Averages class probabilities over flipped copies of an image.

    Flip axes index the image. They must address spatial axes. Probabilities returned by
    predict_fn carry the same spatial axes at the end, so each axis is mapped from the end.
    """
    if len(flips) == 0:
        raise ValueError("flips must contain at least one entry, use () for identity")
    img = np.asarray(image)
    acc = None
    for flip in flips:
        axes = tuple(a if a < 0 else a - img.ndim for a in flip)
        flipped = np.ascontiguousarray(np.flip(img, axis=axes) if axes else img)
        probs = np.asarray(predict_fn(flipped))
        if axes:
            probs = np.flip(probs, axis=axes)
        acc = probs.astype(np.float64) if acc is None else acc + probs
    return (acc / len(flips)).astype(np.float32)


def _shift_plane(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shifts the last two axes by (dy, dx) pixels. Border pixels are replicated, shape is kept."""
    h, w = arr.shape[-2:]
    pad = [(0, 0)] * (arr.ndim - 2) + [(max(dy, 0), max(-dy, 0)), (max(dx, 0), max(-dx, 0))]
    padded = np.pad(arr, pad, mode="edge")
    y0, x0 = max(-dy, 0), max(-dx, 0)
    return np.ascontiguousarray(padded[..., y0 : y0 + h, x0 : x0 + w])


def shift_tta_average(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    shifts: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Averages class probabilities over integer pixel shifts of the model grid.

    The last two axes of image and of the predicted probabilities are (H, W). Each input is
    shifted by (dy, dx) with edge replication, predicted, and shifted back by (-dy, -dx).
    """
    if len(shifts) == 0:
        raise ValueError("shifts must contain at least one entry, use (0, 0) for identity")
    img = np.asarray(image)
    acc = None
    for dy, dx in shifts:
        dy, dx = int(dy), int(dx)
        probs = np.asarray(predict_fn(_shift_plane(img, dy, dx) if (dy or dx) else img))
        if dy or dx:
            probs = _shift_plane(probs, -dy, -dx)
        acc = probs.astype(np.float64) if acc is None else acc + probs
    return (acc / len(shifts)).astype(np.float32)
