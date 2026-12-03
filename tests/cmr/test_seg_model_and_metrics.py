"""Unit tests for cmr.seg.model and cmr.seg.metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cmr.seg.metrics import (
    apply_lcc_postprocessing,
    confusion_matrix,
    global_dice_over_volumes,
    hd95_slice,
    summarize,
    volume_segmentation_metrics,
)
from cmr.seg.model import UNet, load_checkpoint


def test_unet_forward_and_checkpoint_keys(tmp_path: Path) -> None:
    model = UNet(n_channels=1, n_classes=4, init_features=8)
    x = torch.randn(2, 1, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 4, 64, 64)

    expected_prefixes = ("inc.", "down1.", "down2.", "down3.", "down4.", "up1.", "conv1.", "up4.", "conv4.", "outc.")
    keys = list(model.state_dict().keys())
    for prefix in expected_prefixes:
        assert any(k.startswith(prefix) for k in keys)

    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "epoch": 1,
            "best_dice": 0.9,
            "model_state_dict": model.state_dict(),
            "config": {"in_channels": 1, "num_classes": 4, "init_features": 8},
        },
        ckpt_path,
    )
    loaded, bundle = load_checkpoint(ckpt_path, device="cpu")
    assert bundle["epoch"] == 1
    assert torch.allclose(loaded(x), model.eval()(x))

    # Also verify _orig_mod prefix stripping from torch.compile checkpoints.
    compiled_sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    ckpt_compiled = tmp_path / "compiled.pt"
    torch.save(
        {
            "epoch": 2,
            "model_state_dict": compiled_sd,
            "config": {"in_channels": 1, "num_classes": 4, "init_features": 8},
        },
        ckpt_compiled,
    )
    loaded2, _ = load_checkpoint(ckpt_compiled, device="cpu")
    assert torch.allclose(loaded2(x), model.eval()(x))


def test_segmentation_metrics_and_empty_structure_handling() -> None:
    gt = np.zeros((16, 16, 4), dtype=np.uint8)
    gt[4:8, 4:8, :] = 1
    gt[8:12, 4:8, :] = 2
    gt[8:12, 8:12, :] = 3

    cm = confusion_matrix(gt, gt)
    summary = summarize(cm)
    assert summary["mean_dice"] == pytest.approx(1.0)
    assert summary["miou"] == pytest.approx(1.0)
    assert summary["pa"] == pytest.approx(1.0)

    affine = np.diag([1.0, 1.0, 5.0, 1.0])
    perfect = volume_segmentation_metrics(gt, gt, affine)
    for name in ("RV", "MYO", "LV"):
        assert perfect[name]["dice"] == pytest.approx(1.0)
        assert perfect[name]["hd95_mm"] == pytest.approx(0.0)
        assert perfect[name]["status"] == "pass"

    # Missing prediction for RV -> Dice=0, HD95=None (never 0), status='fail'.
    pred_missing_rv = gt.copy()
    pred_missing_rv[pred_missing_rv == 1] = 0
    partial = volume_segmentation_metrics(gt, pred_missing_rv, affine)
    assert partial["RV"]["status"] == "fail"
    assert partial["RV"]["dice"] == 0.0
    assert partial["RV"]["hd95_mm"] is None

    # Both empty -> unavailable, Dice=None.
    gt_no_rv = pred_missing_rv.copy()
    both_empty = volume_segmentation_metrics(gt_no_rv, pred_missing_rv, affine)
    assert both_empty["RV"]["status"] == "unavailable"
    assert both_empty["RV"]["dice"] is None


def test_global_dice_over_two_synthetic_volumes_known_value() -> None:
    # Volume 1 (4x4x2):
    #   RV: TP=2, FP=2, FN=2 (per-volume Dice = 0.5)
    #   MYO: TP=4, FP=0, FN=0 (per-volume Dice = 1.0)
    #   LV: TP=0, FP=0, FN=2 (per-volume Dice = 0.0)
    gt1 = np.zeros((4, 4, 2), dtype=np.uint8)
    pred1 = np.zeros((4, 4, 2), dtype=np.uint8)
    gt1[0, 0:4, 0] = 1
    pred1[0, 2:4, 0] = 1
    pred1[1, 0:2, 0] = 1
    gt1[2, 0:4, 0] = 2
    pred1[2, 0:4, 0] = 2
    gt1[3, 0:2, 0] = 3

    # Volume 2 (4x4x2):
    #   RV: TP=12, FP=0, FN=0 (per-volume Dice = 1.0)
    #   MYO: TP=2, FP=0, FN=2 (per-volume Dice = 2/3)
    #   LV: TP=4, FP=0, FN=0 (per-volume Dice = 1.0)
    gt2 = np.zeros((4, 4, 2), dtype=np.uint8)
    pred2 = np.zeros((4, 4, 2), dtype=np.uint8)
    gt2[0:3, 0:4, 1] = 1
    pred2[0:3, 0:4, 1] = 1
    gt2[2, 0:4, 0] = 2
    pred2[2, 0:2, 0] = 2
    gt2[3, 0:4, 0] = 3
    pred2[3, 0:4, 0] = 3

    result = global_dice_over_volumes([(gt1, pred1), (gt2, pred2)])
    expected_rv = 28.0 / 32.0  # 0.875 (vs per-volume mean 0.75)
    expected_myo = 12.0 / 14.0
    expected_lv = 8.0 / 10.0
    expected_mean = (expected_rv + expected_myo + expected_lv) / 3.0

    assert result["RV"] == pytest.approx(expected_rv)
    assert result["MYO"] == pytest.approx(expected_myo)
    assert result["LV"] == pytest.approx(expected_lv)
    assert result["mean"] == pytest.approx(expected_mean)


def test_hd95_and_lcc_postprocessing() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:8, 2:8] = 3
    mask[15:17, 15:17] = 3  # small disconnected island
    cleaned = apply_lcc_postprocessing(mask)
    assert (cleaned == 3).sum() == 36
    assert cleaned[15, 15] == 0
    assert hd95_slice(cleaned == 3, cleaned == 3, pixel_mm=1.25) == pytest.approx(0.0)


def test_confusion_matrix_matches_numpy_reference_on_skewed_labels() -> None:
    rng = np.random.default_rng(0)
    target = np.zeros((4, 32, 32), dtype=np.int64)
    target[:, 10:20, 10:20] = rng.integers(1, 4, size=(4, 10, 10))
    pred = target.copy()
    pred[:, 12:16, 12:16] = rng.integers(0, 4, size=(4, 4, 4))
    expected = np.zeros((4, 4), dtype=np.int64)
    np.add.at(expected, (target.ravel(), pred.ravel()), 1)
    np.testing.assert_array_equal(confusion_matrix(torch.from_numpy(pred), torch.from_numpy(target)), expected)
