"""Segmentation metrics (Dice, IoU, HD95, ASSD) and LCC post-processing."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch

NUM_CLASSES = 4
CLASS_NAMES = ("Background", "RV", "MYO", "LV")
FOREGROUND = tuple(range(1, NUM_CLASSES))
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def confusion_matrix(pred, target, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Returns a (C, C) int64 confusion matrix. Rows are target, columns are pred."""
    pred_t = torch.as_tensor(pred).reshape(-1).long()
    target_t = torch.as_tensor(target).reshape(-1).long()
    if pred_t.shape != target_t.shape:
        raise ValueError("Prediction and target must have the same size")
    # torch.bincount uses atomic adds. On MPS the heavily skewed background bin made one call take
    # about 2.5 s instead of 0.1 s, so count each (target, pred) pair with plain reductions instead.
    pred_masks = [pred_t == p for p in range(num_classes)]
    counts = torch.stack(
        [(target_t == t).unsqueeze(0).logical_and(torch.stack(pred_masks)).sum(dim=1) for t in range(num_classes)]
    )
    return counts.cpu().numpy().astype(np.int64)


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def summarize(cm: np.ndarray) -> dict[str, Any]:
    """Computes global Dice, IoU, precision, recall, and pixel accuracy from cm."""
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    out: dict[str, Any] = {"dice": {}, "iou": {}, "precision": {}, "recall": {}}
    for c in FOREGROUND:
        name = CLASS_NAMES[c]
        out["dice"][name] = _ratio(2 * tp[c], 2 * tp[c] + fp[c] + fn[c])
        out["iou"][name] = _ratio(tp[c], tp[c] + fp[c] + fn[c])
        out["precision"][name] = _ratio(tp[c], tp[c] + fp[c])
        out["recall"][name] = _ratio(tp[c], tp[c] + fn[c])
    out["mean_dice"] = float(np.nanmean(list(out["dice"].values())))
    out["miou"] = float(np.nanmean(list(out["iou"].values())))
    out["pa"] = _ratio(tp.sum(), cm.sum())
    return out


def _surface_2d(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def hd95_slice(pred: np.ndarray, target: np.ndarray, pixel_mm: float) -> float:
    """95th percentile Hausdorff distance (mm) of one binary 2D slice pair."""
    if not pred.any() or not target.any():
        return float("nan")
    ps, ts = _surface_2d(pred), _surface_2d(target)
    to_target = ndimage.distance_transform_edt(~ts, sampling=pixel_mm)
    to_pred = ndimage.distance_transform_edt(~ps, sampling=pixel_mm)
    return float(np.percentile(np.concatenate([to_target[ps], to_pred[ts]]), 95))


def hd95_per_class(preds: np.ndarray, targets: np.ndarray, pixel_mm: float) -> dict[str, Any]:
    """Mean 2D slice HD95 (mm) per foreground class; one-sided empty slices are skipped."""
    result: dict[str, Any] = {"hd95_mm": {}, "skipped_slices": {}}
    for c in FOREGROUND:
        values: list[float] = []
        skipped = 0
        for p, t in zip(preds, targets):
            p_c, t_c = p == c, t == c
            if p_c.any() and t_c.any():
                values.append(hd95_slice(p_c, t_c, pixel_mm))
            elif p_c.any() != t_c.any():
                skipped += 1
        result["hd95_mm"][CLASS_NAMES[c]] = float(np.mean(values)) if values else float("nan")
        result["skipped_slices"][CLASS_NAMES[c]] = skipped
    return result


def volume_segmentation_metrics(
    gt: np.ndarray,
    pred: np.ndarray,
    affine: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Computes 3D native-grid Dice, HD95 (mm), and ASSD (mm) per foreground class.

    Missing metrics stay None (never zero-filled). One-sided empty structures have
    Dice=0.0, status='fail', and HD95/ASSD=None. Both-empty structures are unavailable.
    """
    gt_arr = np.asarray(gt)
    pred_arr = np.asarray(pred)
    aff = np.asarray(affine, dtype=float)
    if (
        gt_arr.ndim != 3
        or gt_arr.shape != pred_arr.shape
        or aff.shape != (4, 4)
        or not np.isfinite(aff).all()
        or abs(np.linalg.det(aff[:3, :3])) <= 0
    ):
        raise ValueError("Segmentation comparison needs equal 3D grids and a valid mm affine")

    voxel_ml = abs(float(np.linalg.det(aff[:3, :3]))) / 1000.0
    results: dict[str, dict[str, Any]] = {}
    for label, name in ((1, "RV"), (2, "MYO"), (3, "LV")):
        g = gt_arr == label
        p = pred_arr == label
        g_vox = int(np.count_nonzero(g))
        p_vox = int(np.count_nonzero(p))
        vol_err = (p_vox - g_vox) * voxel_ml

        if g_vox == 0 and p_vox == 0:
            results[name] = {
                "status": "unavailable",
                "reason": "both_structures_empty",
                "dice": None,
                "iou": None,
                "precision": None,
                "recall": None,
                "hd95_mm": None,
                "assd_mm": None,
                "gt_voxels": g_vox,
                "pred_voxels": p_vox,
                "volume_error_ml": vol_err,
            }
            continue
        if g_vox > 0 and p_vox == 0:
            results[name] = {
                "status": "fail",
                "reason": "empty_prediction_structure",
                "dice": 0.0,
                "iou": 0.0,
                "precision": None,
                "recall": 0.0,
                "hd95_mm": None,
                "assd_mm": None,
                "gt_voxels": g_vox,
                "pred_voxels": p_vox,
                "volume_error_ml": vol_err,
            }
            continue
        if p_vox > 0 and g_vox == 0:
            results[name] = {
                "status": "fail",
                "reason": "empty_ground_truth_structure",
                "dice": 0.0,
                "iou": 0.0,
                "precision": 0.0,
                "recall": None,
                "hd95_mm": None,
                "assd_mm": None,
                "gt_voxels": g_vox,
                "pred_voxels": p_vox,
                "volume_error_ml": vol_err,
            }
            continue

        def _surface_world(mask: np.ndarray) -> np.ndarray:
            coords = np.argwhere(mask & ~ndimage.binary_erosion(mask))
            return coords @ aff[:3, :3].T + aff[:3, 3]

        x = _surface_world(g)
        y = _surface_world(p)
        dists = np.concatenate([cKDTree(y).query(x)[0], cKDTree(x).query(y)[0]])
        inter = int(np.count_nonzero(g & p))
        union = int(np.count_nonzero(g | p))
        results[name] = {
            "status": "pass",
            "reason": None,
            "dice": float(2 * inter / (g_vox + p_vox)),
            "iou": float(inter / union) if union > 0 else None,
            "precision": float(inter / p_vox) if p_vox > 0 else None,
            "recall": float(inter / g_vox) if g_vox > 0 else None,
            "hd95_mm": float(np.percentile(dists, 95)),
            "assd_mm": float(np.mean(dists)),
            "gt_voxels": g_vox,
            "pred_voxels": p_vox,
            "volume_error_ml": vol_err,
        }
    return results


def keep_largest_connected_component(binary_mask: np.ndarray) -> np.ndarray:
    """Keeps the largest 8-connected region of one 2D binary class mask."""
    labeled, count = ndimage.label(binary_mask, structure=EIGHT_CONNECTED)
    if count <= 1:
        return binary_mask
    sizes = np.bincount(labeled.ravel())
    return labeled == (np.argmax(sizes[1:]) + 1)


def apply_lcc_postprocessing(pred_mask: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Keeps the largest connected region of each foreground class in one 2D slice."""
    cleaned = np.zeros_like(pred_mask)
    for c in range(1, num_classes):
        cleaned[keep_largest_connected_component(pred_mask == c)] = c
    return cleaned


def init_global_counts() -> dict[str, dict[str, int]]:
    """Initializes TP, FP, FN accumulators for foreground structures."""
    return {CLASS_NAMES[c]: {"tp": 0, "fp": 0, "fn": 0} for c in FOREGROUND}


def update_global_counts(
    counts: dict[str, dict[str, int]],
    gt: np.ndarray,
    pred: np.ndarray,
) -> None:
    """Accumulates native-grid TP, FP, FN for RV, MYO, and LV from one volume pair."""
    gt_arr = np.asarray(gt)
    pred_arr = np.asarray(pred)
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"GT shape {gt_arr.shape} does not match pred shape {pred_arr.shape}")
    for c in FOREGROUND:
        name = CLASS_NAMES[c]
        g = gt_arr == c
        p = pred_arr == c
        counts[name]["tp"] += int(np.count_nonzero(g & p))
        counts[name]["fp"] += int(np.count_nonzero(~g & p))
        counts[name]["fn"] += int(np.count_nonzero(g & ~p))


def finalize_global_dice(counts: dict[str, dict[str, int]]) -> dict[str, float | None]:
    """Computes per-structure and mean global Dice from accumulated TP, FP, FN."""
    out: dict[str, float | None] = {}
    valid: list[float] = []
    for c in FOREGROUND:
        name = CLASS_NAMES[c]
        entry = counts[name]
        tp, fp, fn = entry["tp"], entry["fp"], entry["fn"]
        denom = 2 * tp + fp + fn
        val = float(2 * tp / denom) if denom > 0 else None
        out[name] = val
        if val is not None:
            valid.append(val)
    return {
        "mean": float(np.mean(valid)) if valid else None,
        "RV": out["RV"],
        "MYO": out["MYO"],
        "LV": out["LV"],
    }


def finalize_global_counts(counts: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Computes global Dice, IoU, precision, and recall from accumulated TP, FP, FN."""
    per_struct: dict[str, dict[str, float | None]] = {}
    for c in FOREGROUND:
        name = CLASS_NAMES[c]
        entry = counts[name]
        tp, fp, fn = entry["tp"], entry["fp"], entry["fn"]
        dice_den = 2 * tp + fp + fn
        iou_den = tp + fp + fn
        prec_den = tp + fp
        rec_den = tp + fn
        per_struct[name] = {
            "dice": float(2 * tp / dice_den) if dice_den > 0 else None,
            "iou": float(tp / iou_den) if iou_den > 0 else None,
            "precision": float(tp / prec_den) if prec_den > 0 else None,
            "recall": float(tp / rec_den) if rec_den > 0 else None,
        }

    means: dict[str, float | None] = {}
    for metric in ("dice", "iou", "precision", "recall"):
        vals = [per_struct[s][metric] for s in ("RV", "MYO", "LV") if per_struct[s][metric] is not None]
        means[metric] = float(np.mean(vals)) if vals else None
    return {"mean": means, "structures": per_struct}


def global_dice_over_volumes(
    volume_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | None]:
    """Computes global Dice across a sequence of (gt, pred) native-grid volumes."""
    counts = init_global_counts()
    for gt_arr, pred_arr in volume_pairs:
        update_global_counts(counts, gt_arr, pred_arr)
    return finalize_global_dice(counts)


def flatten(summary: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flattens a nested metric summary dict into scalar key-value pairs."""
    row: dict[str, Any] = {}
    for key, value in summary.items():
        if isinstance(value, dict):
            for name, item in value.items():
                row[f"{prefix}{key}_{name}"] = item
        else:
            row[f"{prefix}{key}"] = value
    return row
