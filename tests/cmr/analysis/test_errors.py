from __future__ import annotations

import numpy as np

from cmr.analysis.errors import analyze_slices, classify_error, slice_class_stats, slice_scores


def _disk(n: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:n, :n]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_missed_class_scores_zero_and_is_labeled_missed() -> None:
    gt = np.zeros((64, 64), np.uint8)
    gt[_disk(64, 32, 32, 10)] = 3
    stats = slice_class_stats(gt, np.zeros_like(gt), 3)
    assert stats["dice"] == 0.0 and stats["error_type"].startswith("missed")


def test_perfect_prediction_has_dice_one_and_absent_class_is_skipped() -> None:
    gt = np.zeros((64, 64), np.uint8)
    gt[_disk(64, 32, 32, 10)] = 3
    assert slice_class_stats(gt, gt.copy(), 3)["dice"] == 1.0
    assert slice_class_stats(gt, gt.copy(), 1) is None


def test_over_and_under_segmentation_types() -> None:
    gt = np.zeros((64, 64), np.uint8)
    gt[_disk(64, 32, 32, 8)] = 3
    big, small = np.zeros_like(gt), np.zeros_like(gt)
    big[_disk(64, 32, 32, 16)] = 3
    small[_disk(64, 32, 32, 3)] = 3
    assert slice_class_stats(gt, big, 3)["error_type"].startswith("FP-dominant")
    assert slice_class_stats(gt, small, 3)["error_type"].startswith("FN-dominant")


def test_classify_boundary_error() -> None:
    stats = {"gt_px": 100, "pred_px": 100, "pred_components": 1, "fp_px": 5, "fn_px": 5, "boundary_error_frac": 0.9}
    assert classify_error(stats).startswith("boundary")


def test_slice_scores_sorts_worst_first() -> None:
    gt = np.zeros((2, 64, 64), np.uint8)
    gt[:, 20:40, 20:40] = 3
    pred = gt.copy()
    pred[1] = 0
    meta = [{"patient": "p", "frame": "f", "slice": i, "n_slices": 2} for i in range(2)]
    scores = slice_scores(analyze_slices(gt.astype(float), gt, pred, meta))
    assert scores.iloc[0]["index"] == 1 and scores.iloc[0]["dice"] == 0.0
