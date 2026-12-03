"""Unit tests for cmr.seg.infer and cmr.seg.train."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cmr.data.preprocess import PIPELINE_VERSION
from cmr.seg.infer import UNetPredictor, prepare_volume, restore_labels
from cmr.seg.model import UNet
from cmr.seg.train import DiceCELoss, augment_batch, make_run_dir, train_unet
from cmr.utils.device import get_device_config


def test_prepare_and_restore_labels_roundtrip() -> None:
    rng = np.random.default_rng(7)
    image = rng.normal(50.0, 10.0, size=(48, 56, 4)).astype(np.float32)
    spacing = (1.5, 1.5, 8.0)
    tensor, transform = prepare_volume(image, spacing)
    assert tensor.shape == (4, 1, 256, 256)
    assert tensor.dtype == torch.float32

    model_labels = np.zeros((4, 256, 256), dtype=np.uint8)
    model_labels[:, 110:146, 110:146] = 2
    model_labels[:, 120:136, 120:136] = 3
    restored = restore_labels(model_labels, transform)
    assert restored.shape == image.shape
    assert restored.dtype == np.uint8
    assert set(np.unique(restored)).issubset({0, 1, 2, 3})


def test_unet_predictor_on_synthetic_volume() -> None:
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    predictor = UNetPredictor(model=model, device_cfg=get_device_config("cpu"), batch_size=2)
    image = np.random.default_rng(2).normal(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
    pred, transform = predictor.predict(image, spacing=(1.25, 1.25, 10.0))
    assert pred.shape == (32, 32, 3)
    assert pred.dtype == np.uint8
    assert transform["original_shape"] == [32, 32, 3]


def test_dice_ce_loss_and_augment_batch() -> None:
    loss_fn = DiceCELoss(num_classes=4)
    logits = torch.randn(2, 4, 32, 32, requires_grad=True)
    targets = torch.randint(0, 4, (2, 32, 32))
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None

    images = torch.randn(2, 1, 32, 32)
    aug_img, aug_lab = augment_batch(images, targets, rotate_deg=15.0, scale_range=(0.9, 1.1), prob=1.0)
    assert aug_img.shape == images.shape
    assert aug_lab.shape == targets.shape
    assert aug_lab.dtype == torch.long


def test_make_run_dir_collision_and_invalid_name(tmp_path: Path) -> None:
    first = make_run_dir(tmp_path, "baseline")
    second = make_run_dir(tmp_path, "baseline")
    assert first == tmp_path / "baseline"
    assert second == tmp_path / "baseline-2"
    assert first.is_dir()
    assert second.is_dir()

    for bad_name in ("bad/name", "bad name", "../escape", "run.1"):
        with pytest.raises(ValueError):
            make_run_dir(tmp_path, bad_name)


def test_train_unet_writes_expected_run_outputs(tmp_path: Path) -> None:
    data_dir = tmp_path / "preprocessed"
    for split, n_slices in (("train", 4), ("val", 2)):
        sdir = data_dir / split
        sdir.mkdir(parents=True)
        for i in range(n_slices):
            img = torch.randn(1, 32, 32, dtype=torch.float32)
            lab = torch.zeros(32, 32, dtype=torch.long)
            lab[4:10, 4:10] = 1
            lab[12:24, 12:24] = 2
            lab[15:21, 15:21] = 3
            torch.save(
                {"image": img, "label": lab, "meta": {"patient": f"p{i}", "frame": f"p{i}_frame01", "slice": 0}},
                sdir / f"p{i}_frame01_slice00.pt",
            )
    (data_dir / "preprocess_split.json").write_text(json.dumps({"version": "v2"}), encoding="utf-8")

    cfg = {
        "seed": 42,
        "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4, "target_size": [32, 32], "pixel_mm": 1.25},
        "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "warmup_epochs": 0, "weight_decay": 1e-4, "eta_min": 1e-6, "use_augment": False},
    }
    run_dir = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="smoke",
        device_cfg=get_device_config("cpu"),
        limit=4,
    )
    expected = {"best.pt", "config.yaml", "history.csv", "tb", "curves.png", "metrics.json"}
    assert {p.name for p in run_dir.iterdir()} == expected
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_epoch"] == 1
    assert metrics["split_sha256"] is not None


def test_unet_predictor_rejects_non_v2_preprocess_version(tmp_path: Path) -> None:
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    base_cfg = {"in_channels": 1, "num_classes": 4, "init_features": 4}

    for bad_ver in ("acdc_v1_legacy", None):
        bad_ckpt = tmp_path / f"bad_{bad_ver}.pt"
        torch.save(
            {
                "epoch": 1,
                "model_state_dict": model.state_dict(),
                "config": {**base_cfg, "preprocess_version": bad_ver},
            },
            bad_ckpt,
        )
        with pytest.raises(ValueError, match="preprocess_version"):
            UNetPredictor(checkpoint=bad_ckpt, device_cfg=get_device_config("cpu"))

    good_ckpt = tmp_path / "good_v2.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "config": {**base_cfg, "preprocess_version": PIPELINE_VERSION},
        },
        good_ckpt,
    )
    predictor = UNetPredictor(checkpoint=good_ckpt, device_cfg=get_device_config("cpu"))
    assert predictor.model is not None


def test_train_unet_validates_before_creating_run_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "preprocessed"
    for split in ("train", "val"):
        sdir = data_dir / split
        sdir.mkdir(parents=True)
        torch.save(
            {"image": torch.randn(1, 16, 16), "label": torch.zeros(16, 16, dtype=torch.long)},
            sdir / "p1_frame01_slice00.pt",
        )
    runs_dir = tmp_path / "runs"
    base_cfg = {
        "seed": 42,
        "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4},
        "train": {"epochs": 1, "batch_size": 2},
    }

    # Missing preprocess_split.json must fail without creating runs_dir.
    with pytest.raises(FileNotFoundError, match="preprocess_split.json"):
        train_unet(base_cfg, data_dir=data_dir, runs_dir=runs_dir, run_name="nosplit", device_cfg=get_device_config("cpu"))
    assert not runs_dir.exists()

    (data_dir / "preprocess_split.json").write_text(json.dumps({"version": PIPELINE_VERSION}), encoding="utf-8")

    # Invalid epochs / batch_size must fail before make_run_dir.
    for bad_train in ({"epochs": 0, "batch_size": 2}, {"epochs": 1, "batch_size": 0}):
        with pytest.raises(ValueError):
            train_unet(
                {**base_cfg, "train": bad_train},
                data_dir=data_dir,
                runs_dir=runs_dir,
                run_name="badcfg",
                device_cfg=get_device_config("cpu"),
            )
    assert not runs_dir.exists()
