"""Regression and unit tests for Stage 2 and Stage 3 config switches."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from cmr.analysis.errors import run_error_analysis
from cmr.data.preprocess import PIPELINE_VERSION
from cmr.paths import PROJECT_ROOT
from cmr.seg.infer import UNetPredictor, prepare_volume
from cmr.seg.model import UNet, load_checkpoint
from cmr.seg.train import (
    ACDCDataset,
    DiceCELoss,
    apply_intensity_aug,
    augment_batch,
    compute_oversample_weights,
    train_unet,
)
from cmr.utils.device import get_device_config


def _old_dice_ce_formula(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Reference copy of the pre-Stage-23 DiceCELoss formula."""
    logits_f = logits.float()
    ce = F.cross_entropy(logits_f, targets)
    probs = F.softmax(logits_f, dim=1)[:, 1:]
    onehot = F.one_hot(targets, 4).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (total + eps)
    return ce + (1.0 - dice.mean())


def _old_augment_batch_formula(
    images: torch.Tensor,
    labels: torch.Tensor,
    rotate_deg: float,
    scale_range: tuple[float, float],
    prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference copy of the pre-Stage-23 augment_batch function."""
    import math

    n = images.size(0)
    device = images.device
    apply_mask = (torch.rand(n, device=device) < prob).float()
    angle = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(rotate_deg) * apply_mask
    scale = 1.0 + (torch.empty(n, device=device).uniform_(*scale_range) - 1.0) * apply_mask
    cos_a, sin_a = torch.cos(angle) / scale, torch.sin(angle) / scale
    zeros = torch.zeros_like(cos_a)
    theta = torch.stack(
        [
            torch.stack([cos_a, -sin_a, zeros], dim=1),
            torch.stack([sin_a, cos_a, zeros], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    aug_images = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)
    aug_labels = F.grid_sample(
        labels.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
    )
    return aug_images, aug_labels.squeeze(1).long()


def test_dice_ce_loss_default_regression() -> None:
    loss_fn = DiceCELoss(num_classes=4)

    # Analytic hard-coded check: zero logits with balanced 4-class targets (8 px each).
    # CE = ln(4) = 1.3862943611, Dice = (2*2 + 1e-5)/(16 + 1e-5) = 0.2500004687.
    zero_logits = torch.zeros((2, 4, 4, 4), dtype=torch.float32)
    balanced_targets = torch.arange(32, dtype=torch.long).remainder(4).view(2, 4, 4)
    analytic_expected = 2.1362938923701836
    assert float(loss_fn(zero_logits, balanced_targets).item()) == pytest.approx(analytic_expected, abs=1e-6)

    # Fixed random batch compared directly against the reference formula.
    torch.manual_seed(1234)
    logits = torch.randn(3, 4, 16, 16)
    targets = torch.randint(0, 4, (3, 16, 16))
    expected = _old_dice_ce_formula(logits, targets)
    actual = loss_fn(logits, targets)
    assert torch.allclose(actual, expected, atol=0.0, rtol=0.0)


def test_augment_batch_default_regression() -> None:
    torch.manual_seed(7)
    images = torch.randn(4, 1, 24, 24)
    labels = torch.randint(0, 4, (4, 24, 24))

    torch.manual_seed(99)
    ref_img, ref_lab = _old_augment_batch_formula(images, labels, 15.0, (0.9, 1.1), 0.5)
    ref_next = torch.rand(4)

    torch.manual_seed(99)
    aug_img, aug_lab = augment_batch(images, labels, 15.0, (0.9, 1.1), 0.5, translate_frac=0.0)
    aug_next = torch.rand(4)

    assert torch.equal(aug_img, ref_img)
    assert torch.equal(aug_lab, ref_lab)
    assert torch.equal(aug_next, ref_next)


def _save_slice(
    folder: Path,
    filename: str,
    fill_value: float,
    *,
    meta: dict[str, object] | None = None,
    size: int = 32,
) -> None:
    img = torch.full((1, size, size), fill_value, dtype=torch.float32)
    lab = torch.zeros((size, size), dtype=torch.long)
    lab[4:10, 4:10] = 1
    lab[12:24, 12:24] = 2
    lab[15:21, 15:21] = 3
    payload: dict[str, object] = {"image": img, "label": lab}
    if meta is not None:
        payload["meta"] = meta
    torch.save(payload, folder / filename)


def test_slice_context_3_dataset_checkpoint_predictor_and_errors(tmp_path: Path) -> None:
    data_dir = tmp_path / "preprocessed"
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Two patients and two frames with distinct constant intensities to check isolation.
    specs = [
        ("patient001_frame01_slice00.pt", 1.0, {"patient": "patient001", "frame": "patient001_frame01", "slice": 0, "n_slices": 3}),
        ("patient001_frame01_slice01.pt", 2.0, {"patient": "patient001", "frame": "patient001_frame01", "slice": 1, "n_slices": 3}),
        ("patient001_frame01_slice02.pt", 3.0, {"patient": "patient001", "frame": "patient001_frame01", "slice": 2, "n_slices": 3}),
        ("patient001_frame02_slice00.pt", 10.0, {"patient": "patient001", "frame": "patient001_frame02", "slice": 0, "n_slices": 2}),
        ("patient001_frame02_slice01.pt", 20.0, {"patient": "patient001", "frame": "patient001_frame02", "slice": 1, "n_slices": 2}),
        ("patient002_frame01_slice00.pt", 100.0, {"patient": "patient002", "frame": "patient002_frame01", "slice": 0, "n_slices": 1}),
    ]
    for name, val, meta in specs:
        _save_slice(train_dir, name, val, meta=meta)
    for name, val, meta in specs[:3]:
        _save_slice(val_dir, name, val, meta=meta)
    (data_dir / "preprocess_split.json").write_text(json.dumps({"version": PIPELINE_VERSION}), encoding="utf-8")

    ds3 = ACDCDataset(train_dir, slice_context=3)
    assert ds3.images.shape == (6, 3, 32, 32)
    assert ds3[0][0].shape == (3, 32, 32)
    assert torch.isfinite(ds3.images).all()

    expected_triplets = [
        (1.0, 1.0, 2.0),
        (1.0, 2.0, 3.0),
        (2.0, 3.0, 3.0),
        (10.0, 10.0, 20.0),
        (10.0, 20.0, 20.0),
        (100.0, 100.0, 100.0),
    ]
    for idx, triplet in enumerate(expected_triplets):
        means = tuple(float(ds3.images[idx, c].mean().item()) for c in range(3))
        assert means == triplet

    # Verifies filename fallback works when meta is absent.
    nometa_dir = tmp_path / "nometa"
    nometa_dir.mkdir()
    _save_slice(nometa_dir, "p1_frame01_slice00.pt", 5.0)
    _save_slice(nometa_dir, "p1_frame01_slice01.pt", 6.0)
    _save_slice(nometa_dir, "p2_frame01_slice00.pt", 9.0)
    ds_nometa = ACDCDataset(nometa_dir, slice_context=3)
    assert tuple(float(ds_nometa.images[0, c].mean().item()) for c in range(3)) == (5.0, 5.0, 6.0)
    assert tuple(float(ds_nometa.images[1, c].mean().item()) for c in range(3)) == (5.0, 6.0, 6.0)
    assert tuple(float(ds_nometa.images[2, c].mean().item()) for c in range(3)) == (9.0, 9.0, 9.0)

    # Trains 1 epoch with slice_context=3 and verifies checkpoint, predictor, and error analysis.
    cfg = {
        "seed": 42,
        "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4, "target_size": [32, 32], "pixel_mm": 1.25},
        "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "warmup_epochs": 0, "use_augment": False, "slice_context": 3},
    }
    cpu = get_device_config("cpu")
    run_dir = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="ctx3",
        device_cfg=cpu,
        track=False,
        evaluate_test=False,
    )
    ckpt_path = run_dir / "best.pt"
    loaded, bundle = load_checkpoint(ckpt_path, device="cpu")
    assert bundle["config"]["slice_context"] == 3
    assert bundle["config"]["in_channels"] == 3
    assert list(loaded.state_dict().keys()) == list(UNet(n_channels=3, n_classes=4, init_features=4).state_dict().keys())

    # Prepares 3-slice inference stack and verifies edge replication and UNetPredictor compatibility.
    vol = np.zeros((32, 32, 4), dtype=np.float32)
    for z in range(4):
        vol[:, :, z] = float(z + 1) * 10.0 + np.linspace(0.0, 1.0, 32, dtype=np.float32)[:, None]
    prepared3, transform = prepare_volume(vol, (1.25, 1.25, 8.0), slice_context=3)
    assert prepared3.shape == (4, 3, 256, 256)
    assert torch.isfinite(prepared3).all()
    assert torch.equal(prepared3[0, 0], prepared3[0, 1])
    assert torch.equal(prepared3[0, 2], prepared3[1, 1])
    assert torch.equal(prepared3[-1, 2], prepared3[-1, 1])
    assert torch.equal(prepared3[-1, 0], prepared3[-2, 1])

    predictor = UNetPredictor(checkpoint=ckpt_path, device_cfg=cpu, batch_size=2)
    assert predictor.slice_context == 3
    pred_prepared, _ = predictor.predict_prepared(prepared3, transform)
    pred_vol, _ = predictor.predict(vol, (1.25, 1.25, 8.0))
    assert pred_prepared.shape == vol.shape
    assert pred_vol.shape == vol.shape
    assert np.array_equal(pred_prepared, pred_vol)
    assert set(np.unique(pred_vol)).issubset({0, 1, 2, 3})

    # Verifies error analysis handles 3-channel checkpoints using the center channel.
    err_out = tmp_path / "errors"
    summary = run_error_analysis(ckpt_path, val_dir, err_out, top=2, device="cpu", batch_size=2)
    assert summary["n_slices"] == 3
    assert (err_out / "worst_page1.png").is_file()


def test_translate_frac_shifts_within_range() -> None:
    size = 32
    images = torch.zeros((12, 1, size, size), dtype=torch.float32)
    labels = torch.zeros((12, size, size), dtype=torch.long)
    images[:, :, 12:20, 12:20] = 1.0
    labels[:, 12:20, 12:20] = 2

    torch.manual_seed(11)
    translate_frac = 0.15
    aug_img, aug_lab = augment_batch(
        images, labels, rotate_deg=0.0, scale_range=(1.0, 1.0), prob=1.0, translate_frac=translate_frac
    )
    assert aug_img.shape == images.shape
    assert aug_lab.shape == labels.shape
    assert aug_lab.dtype == torch.long
    assert torch.isfinite(aug_img).all()
    assert not torch.equal(aug_img, images)

    # Checks centroid shift stays within translate_frac * (size / 2) plus grid rounding tolerance.
    max_shift_px = translate_frac * (size / 2.0) + 1.0
    ys = torch.arange(size, dtype=torch.float32)
    xs = torch.arange(size, dtype=torch.float32)
    orig_cy, orig_cx = 15.5, 15.5
    for i in range(images.size(0)):
        mask = aug_lab[i] == 2
        assert mask.any()
        coords = mask.nonzero(as_tuple=False).float()
        cy, cx = float(coords[:, 0].mean().item()), float(coords[:, 1].mean().item())
        assert abs(cy - orig_cy) <= max_shift_px
        assert abs(cx - orig_cx) <= max_shift_px
        assert ys.numel() == size and xs.numel() == size

    with pytest.raises(ValueError, match="translate_frac"):
        augment_batch(images, labels, rotate_deg=0.0, scale_range=(1.0, 1.0), prob=1.0, translate_frac=-0.1)


def test_intensity_aug_range_and_labels_unchanged() -> None:
    torch.manual_seed(21)
    images = torch.linspace(0.0, 2.0, steps=16 * 16, dtype=torch.float32).view(1, 1, 16, 16).repeat(6, 1, 1, 1)
    images[0] = 0.5  # Constant slice verifies zero-span safety.
    labels = torch.randint(0, 4, (6, 16, 16))
    labels_before = labels.clone()

    unchanged = apply_intensity_aug(images, prob=0.0)
    assert torch.equal(unchanged, images)

    torch.manual_seed(22)
    aug = apply_intensity_aug(images, prob=1.0)
    assert aug.shape == images.shape
    assert torch.isfinite(aug).all()
    assert not torch.allclose(aug[1:], images[1:])
    assert torch.equal(labels, labels_before)

    # For non-negative images in [0, 2], scale in [0.8, 1.2] and shift in [-0.1, 0.1]
    # keep min/max within [-0.1, 2.5], and gamma preserves the scaled min/max.
    assert float(aug.min().item()) >= -0.1 - 1e-5
    assert float(aug.max().item()) <= 2.0 * 1.2 + 0.1 + 1e-5


def test_oversample_small_weights_from_labels(tmp_path: Path) -> None:
    labels = torch.zeros((5, 32, 32), dtype=torch.long)
    # Slice 0: no foreground -> 1.0
    # Slice 1: RV=200, MYO=200 -> 1.0
    labels[1, 0:10, 0:20] = 1
    labels[1, 10:20, 0:20] = 2
    # Slice 2: RV=50 (<150), MYO=200 -> 2.0
    labels[2, 0:5, 0:10] = 1
    labels[2, 10:20, 0:20] = 2
    # Slice 3: RV=150, LV=149 (<150) -> 2.0
    labels[3, 0:10, 0:15] = 1
    labels[3, 15:25, 0:15] = 3
    labels[3, 15, 0] = 0
    # Slice 4: RV=150, MYO=150, LV=150 -> 1.0
    labels[4, 0:10, 0:15] = 1
    labels[4, 10:20, 0:15] = 2
    labels[4, 20:30, 0:15] = 3

    weights = compute_oversample_weights(labels, num_classes=4)
    assert weights.tolist() == [1.0, 1.0, 2.0, 2.0, 1.0]

    # Smoke test train_unet with oversample_small=True.
    data_dir = tmp_path / "data"
    for split in ("train", "val"):
        sdir = data_dir / split
        sdir.mkdir(parents=True)
        for i in range(4):
            _save_slice(sdir, f"p{i}_frame01_slice00.pt", float(i), meta={"patient": f"p{i}", "frame": f"p{i}_frame01", "slice": 0})
    (data_dir / "preprocess_split.json").write_text(json.dumps({"version": PIPELINE_VERSION}), encoding="utf-8")
    cfg = {
        "seed": 42,
        "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4, "target_size": [32, 32]},
        "train": {"epochs": 1, "batch_size": 2, "warmup_epochs": 0, "use_augment": False, "oversample_small": True, "intensity_aug": True},
    }
    run_dir = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="oversample",
        device_cfg=get_device_config("cpu"),
        track=False,
        evaluate_test=False,
    )
    assert (run_dir / "best.pt").is_file()


def test_dice_modes_batch_sample_hybrid() -> None:
    torch.manual_seed(31)
    logits = torch.randn(2, 4, 16, 16, requires_grad=True)
    targets = torch.zeros((2, 16, 16), dtype=torch.long)
    targets[0, 2:14, 2:14] = 1
    targets[0, 14:16, 0:4] = 2
    targets[1, 0:2, 0:2] = 1  # Small RV only; MYO and LV absent on slice 1.

    losses: dict[str, torch.Tensor] = {}
    for mode in ("batch", "sample", "hybrid"):
        logits_m = logits.detach().clone().requires_grad_(True)
        loss = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, dice_mode=mode)(logits_m, targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits_m.grad is not None and torch.isfinite(logits_m.grad).all()
        losses[mode] = loss.detach()

    assert torch.allclose(losses["hybrid"], 0.5 * losses["batch"] + 0.5 * losses["sample"], atol=1e-6)

    # All-background batch stays finite in sample mode while CE remains active.
    empty_targets = torch.zeros((2, 16, 16), dtype=torch.long)
    logits_empty = logits.detach().clone().requires_grad_(True)
    empty_loss = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=1.0, dice_mode="sample")(logits_empty, empty_targets)
    assert torch.isfinite(empty_loss)
    assert torch.allclose(empty_loss, F.cross_entropy(logits_empty, empty_targets), atol=1e-6)
    empty_loss.backward()
    assert logits_empty.grad is not None and torch.isfinite(logits_empty.grad).all()


def test_ce_modes_standard_topk_focal() -> None:
    torch.manual_seed(41)
    logits = torch.randn(2, 4, 16, 16)
    targets = torch.randint(0, 4, (2, 16, 16))

    std_loss = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, ce_mode="standard")(logits, targets)
    topk_loss = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, ce_mode="topk", topk_frac=0.2)(logits, targets)
    topk_all = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, ce_mode="topk", topk_frac=1.0)(logits, targets)
    focal_loss = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, ce_mode="focal", focal_gamma=2.0)(logits, targets)
    focal_zero = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, ce_mode="focal", focal_gamma=0.0)(logits, targets)

    for val in (std_loss, topk_loss, focal_loss):
        assert torch.isfinite(val)
    assert float(topk_loss.item()) >= float(std_loss.item())
    assert torch.allclose(topk_all, std_loss, atol=1e-6)
    assert float(focal_loss.item()) <= float(std_loss.item())
    assert torch.allclose(focal_zero, std_loss, atol=1e-6)

    for mode in ("standard", "topk", "focal"):
        x = logits.detach().clone().requires_grad_(True)
        loss = DiceCELoss(num_classes=4, ce_mode=mode)(x, targets)
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_tversky_beta_behavior() -> None:
    torch.manual_seed(51)
    logits = torch.randn(2, 4, 12, 12)
    targets = torch.randint(0, 4, (2, 12, 12))

    # beta=0.5 matches default soft Dice exactly.
    default_loss = DiceCELoss(num_classes=4)(logits, targets)
    beta_half = DiceCELoss(num_classes=4, tversky_beta=0.5)(logits, targets)
    assert torch.allclose(beta_half, default_loss, atol=0.0, rtol=0.0)

    # FN-heavy case: foreground present in GT, model predicts background everywhere.
    fn_targets = torch.zeros((1, 8, 8), dtype=torch.long)
    fn_targets[:, 0:4, 0:4] = 1
    fn_logits = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    fn_logits[:, 0] = 3.0
    fn_logits[:, 1] = -1.0
    low_beta = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, tversky_beta=0.3)(fn_logits, fn_targets)
    high_beta = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, tversky_beta=0.7)(fn_logits, fn_targets)
    assert float(high_beta.item()) > float(low_beta.item())

    # FP-heavy case: small GT, model predicts class 1 everywhere.
    fp_targets = torch.zeros((1, 8, 8), dtype=torch.long)
    fp_targets[:, 0:2, 0:2] = 1
    fp_logits = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    fp_logits[:, 1] = 3.0
    fp_low_beta = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, tversky_beta=0.3)(fp_logits, fp_targets)
    fp_high_beta = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, tversky_beta=0.7)(fp_logits, fp_targets)
    assert float(fp_low_beta.item()) > float(fp_high_beta.item())

    x = fn_logits.detach().clone().requires_grad_(True)
    loss = DiceCELoss(num_classes=4, tversky_beta=0.7)(x, fn_targets)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_class_weights_behavior() -> None:
    torch.manual_seed(61)
    logits = torch.randn(2, 4, 12, 12)
    targets = torch.randint(0, 4, (2, 12, 12))

    # Unit weights match unweighted loss in both batch and sample modes.
    for dice_mode in ("batch", "sample", "hybrid"):
        for ce_mode in ("standard", "topk", "focal"):
            unweighted = DiceCELoss(num_classes=4, dice_mode=dice_mode, ce_mode=ce_mode)(logits, targets)
            unit_weighted = DiceCELoss(
                num_classes=4,
                dice_mode=dice_mode,
                ce_mode=ce_mode,
                class_weights=[1.0, 1.0, 1.0, 1.0],
            )(logits, targets)
            assert torch.allclose(unit_weighted, unweighted, atol=1e-5)

    # Up-weighting a poorly predicted class raises both CE and Dice losses.
    t = torch.zeros((1, 8, 8), dtype=torch.long)
    t[:, 0:4, 0:4] = 1
    t[:, 4:8, 0:4] = 2
    t[:, 4:8, 4:8] = 3
    good_except_rv = torch.full((1, 4, 8, 8), -4.0)
    good_except_rv[:, 0, 0:4, 4:8] = 4.0
    good_except_rv[:, 0, 0:4, 0:4] = 4.0  # RV mispredicted as BG.
    good_except_rv[:, 2, 4:8, 0:4] = 4.0
    good_except_rv[:, 3, 4:8, 4:8] = 4.0

    ce_unw = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0)(good_except_rv, t)
    ce_w = DiceCELoss(num_classes=4, ce_weight=1.0, dice_weight=0.0, class_weights=[1.0, 5.0, 1.0, 1.0])(
        good_except_rv, t
    )
    assert float(ce_w.item()) > float(ce_unw.item())

    dice_unw = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0)(good_except_rv, t)
    dice_w = DiceCELoss(num_classes=4, ce_weight=0.0, dice_weight=1.0, class_weights=[1.0, 5.0, 1.0, 1.0])(
        good_except_rv, t
    )
    assert float(dice_w.item()) > float(dice_unw.item())

    with pytest.raises(ValueError, match="length"):
        DiceCELoss(num_classes=4, class_weights=[1.0, 2.0])


def test_default_yaml_contains_all_stage23_defaults() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    train_cfg = cfg["train"]
    assert train_cfg["slice_context"] == 1
    assert train_cfg["translate_frac"] == 0.0
    assert train_cfg["intensity_aug"] is False
    assert train_cfg["oversample_small"] is False
    assert train_cfg["dice_mode"] == "batch"
    assert train_cfg["ce_mode"] == "standard"
    assert train_cfg["topk_frac"] == 0.2
    assert train_cfg["focal_gamma"] == 2.0
    assert train_cfg["tversky_beta"] == 0.5
    assert train_cfg["class_weights"] is None
