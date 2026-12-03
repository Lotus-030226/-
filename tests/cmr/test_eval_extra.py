from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cmr.analysis.eval_extra import dice_from_confusion, evaluate_extra_source
from cmr.seg.model import UNet


def test_dice_from_confusion_values() -> None:
    cm = np.zeros((4, 4), dtype=np.int64)
    cm[1, 1], cm[1, 0], cm[0, 1] = 8, 2, 2   # RV: tp 8, fn 2, fp 2 -> dice 0.8
    d = dice_from_confusion(cm)
    assert d["RV"] == 0.8 and d["MYO"] is None and d["mean"] == 0.8


def test_evaluate_extra_source_filters_vendor(tmp_path: Path) -> None:
    src = tmp_path / "extra"
    (src / "train").mkdir(parents=True)
    for case, vendor in (("c1", "Canon"), ("c2", "Philips")):
        lab = torch.zeros(32, 32, dtype=torch.long)
        lab[8:20, 8:20] = 3
        torch.save({"image": torch.randn(1, 32, 32), "label": lab,
                    "meta": {"patient": case, "frame": f"{case}_frameED", "slice": 0, "n_slices": 1, "vendor": vendor}},
                   src / "train" / f"{case}_frameED_slice00.pt")
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    ckpt = tmp_path / "m.pt"
    torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                "config": {"in_channels": 1, "num_classes": 4, "init_features": 4}}, ckpt)
    res = evaluate_extra_source(ckpt, src, vendors=["Canon"], out_dir=tmp_path / "out", device="cpu")
    assert res["n_cases"] == 1 and res["n_slices"] == 1
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["vendors"] == ["Canon"]
    assert (tmp_path / "out" / "per_case.csv").is_file()
