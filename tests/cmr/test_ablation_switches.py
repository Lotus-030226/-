"""Tests for the config switches used by the ablation ladder."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from cmr.cli import apply_overrides
from cmr.seg.train import train_unet
from cmr.utils.device import get_device_config


def test_apply_overrides_sets_nested_values_and_parses_yaml() -> None:
    base = {"train": {"loss": "ce_dice", "lr": 0.001}}
    out = apply_overrides(base, ["train.dice_weight=0", "train.optimizer=adam", "train.scale_range=[0.8, 1.2]", "seed=7"])
    assert out["train"]["dice_weight"] == 0 and out["train"]["optimizer"] == "adam"
    assert out["train"]["scale_range"] == [0.8, 1.2] and out["seed"] == 7
    assert base == {"train": {"loss": "ce_dice", "lr": 0.001}}  # input is not changed


def test_apply_overrides_rejects_bad_items() -> None:
    with pytest.raises(ValueError, match="KEY=VALUE"):
        apply_overrides({}, ["train.lr"])
    with pytest.raises(ValueError, match="non-mapping"):
        apply_overrides({"train": 1}, ["train.lr=2"])


def _tiny_data(root: Path) -> Path:
    for split, n in (("train", 4), ("val", 2)):
        d = root / split
        d.mkdir(parents=True)
        for i in range(n):
            lab = torch.zeros(32, 32, dtype=torch.long)
            lab[12:24, 12:24] = 2
            lab[15:21, 15:21] = 3
            torch.save({"image": torch.randn(1, 32, 32), "label": lab, "meta": {"frame": f"p{i}_frame01"}}, d / f"p{i}_frame01_slice00.pt")
    (root / "preprocess_split.json").write_text(json.dumps({"version": "v2"}), encoding="utf-8")
    return root


def _run(tmp_path: Path, name: str, **train_over) -> Path:
    cfg = {
        "seed": 1,
        "ablation_step": "A1",
        "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4, "target_size": [32, 32], "pixel_mm": 1.25},
        "train": {"epochs": 3, "batch_size": 2, "lr": 1e-3, "warmup_epochs": 0, "weight_decay": 1e-4, "eta_min": 1e-6, "use_augment": False, **train_over},
    }
    return train_unet(cfg, data_dir=_tiny_data(tmp_path / name), runs_dir=tmp_path / "runs", run_name=name,
                      device_cfg=get_device_config("cpu"), track=False)


def _lrs(run_dir: Path) -> list[float]:
    rows = list(csv.DictReader(open(run_dir / "history.csv")))
    return [float(r["lr"]) for r in rows]


def test_constant_scheduler_keeps_lr_and_cosine_decays(tmp_path: Path) -> None:
    const = _lrs(_run(tmp_path, "const", scheduler="constant"))
    cos = _lrs(_run(tmp_path, "cos", scheduler="cosine"))
    assert const == [1e-3, 1e-3, 1e-3]
    assert cos[0] == 1e-3 and cos[-1] < cos[0]


def test_adam_and_adamw_both_train_and_bad_names_fail(tmp_path: Path) -> None:
    assert _run(tmp_path, "adam", optimizer="adam").is_dir()
    assert _run(tmp_path, "adamw", optimizer="adamw").is_dir()
    with pytest.raises(ValueError, match="optimizer"):
        _run(tmp_path, "badopt", optimizer="sgd")
    with pytest.raises(ValueError, match="scheduler"):
        _run(tmp_path, "badsch", scheduler="step")


def test_ablation_step_is_saved_in_config(tmp_path: Path) -> None:
    run = _run(tmp_path, "tag")
    assert "ablation_step: A1" in (run / "config.yaml").read_text(encoding="utf-8")
