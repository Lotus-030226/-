"""Unit tests for cmr.data.preprocess (v2 preprocessing)."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from cmr.data.preprocess import (
    TARGET_SIZE,
    center_crop_or_pad,
    normalize_intensity,
    preprocess_acdc,
    process_volume,
    resample_in_plane,
    split_patients,
)
from cmr.paths import PROJECT_ROOT


def test_split_patients_is_stratified_and_disjoint() -> None:
    groups = {f"patient{i:03d}": ["NOR", "DCM", "HCM", "MINF", "RV"][i % 5] for i in range(25)}
    train, val = split_patients(groups, val_fraction=0.2, seed=42)
    assert len(train) == 20
    assert len(val) == 5
    assert not (set(train) & set(val))
    assert sorted(train + val) == sorted(groups)
    # Deterministic with the same seed.
    assert (train, val) == split_patients(groups, val_fraction=0.2, seed=42)


def test_center_crop_or_pad_both_directions() -> None:
    small = np.ones((10, 12), dtype=np.float32) * 5.0
    padded = center_crop_or_pad(small, size=16, pad_value=-1.0)
    assert padded.shape == (16, 16)
    assert padded[0, 0] == -1.0
    assert padded[3:13, 2:14].min() == 5.0

    large = np.arange(20 * 20, dtype=np.float32).reshape(20, 20)
    cropped = center_crop_or_pad(large, size=10, pad_value=0.0)
    assert cropped.shape == (10, 10)
    assert np.array_equal(cropped, large[5:15, 5:15])


def test_resample_and_process_volume() -> None:
    rng = np.random.default_rng(0)
    image = rng.normal(100.0, 20.0, size=(32, 40, 5)).astype(np.float32)
    label = np.zeros((32, 40, 5), dtype=np.uint8)
    label[10:20, 12:24, :] = 2
    label[13:17, 15:21, :] = 3

    res_img, res_lab = resample_in_plane(image, label, spacing=(2.5, 2.5, 10.0))
    assert res_img.shape == (64, 80, 5)
    assert res_lab is not None and res_lab.shape == (64, 80, 5)
    assert set(np.unique(res_lab)).issubset({0, 1, 2, 3})

    normed = normalize_intensity(res_img)
    assert abs(float(normed.mean())) < 1e-4

    slices = process_volume(image, label, spacing=(2.5, 2.5, 10.0))
    assert len(slices) == 5
    for img_s, lab_s in slices:
        assert img_s.shape == (TARGET_SIZE, TARGET_SIZE)
        assert img_s.dtype == np.float32
        assert lab_s is not None and lab_s.shape == (TARGET_SIZE, TARGET_SIZE)
        assert lab_s.dtype == np.uint8


def test_preprocess_acdc_synthetic_dataset(tmp_path: Path) -> None:
    acdc = tmp_path / "ACDC"
    affine = np.diag([2.5, 2.5, 10.0, 1.0])
    classes = ("NOR", "MINF", "DCM", "HCM", "RV")

    def _make_patient(split: str, pid: str, grp: str) -> None:
        pdir = acdc / split / pid
        pdir.mkdir(parents=True)
        (pdir / "Info.cfg").write_text(
            f"ED: 1\nES: 2\nGroup: {grp}\nHeight: 170\nNbFrame: 10\nWeight: 70\n",
            encoding="utf-8",
        )
        img = np.random.default_rng(1).normal(50, 10, size=(24, 24, 2)).astype(np.float32)
        lab = np.zeros((24, 24, 2), dtype=np.uint8)
        lab[8:16, 8:16, :] = 3
        for frame in (1, 2):
            nib.save(nib.Nifti1Image(img, affine), str(pdir / f"{pid}_frame{frame:02d}.nii.gz"))
            nib.save(nib.Nifti1Image(lab, affine), str(pdir / f"{pid}_frame{frame:02d}_gt.nii.gz"))

    for i in range(10):
        _make_patient("training", f"patient{i + 1:03d}", classes[i % 5])
    _make_patient("testing", "patient101", "NOR")

    out_dir = tmp_path / "preprocessed"
    record = preprocess_acdc(acdc, out_dir, val_fraction=0.2, seed=42)
    assert (out_dir / "preprocess_split.json").is_file()
    assert len(record["patients"]["val"]) == 5
    assert len(record["patients"]["train"]) == 5
    assert record["patients"]["test"] == ["patient101"]

    pt_files = sorted((out_dir / "test").glob("*.pt"))
    assert len(pt_files) == 4  # 2 frames x 2 slices
    sample = torch.load(pt_files[0], map_location="cpu", weights_only=True)
    assert sample["image"].shape == (1, TARGET_SIZE, TARGET_SIZE)
    assert sample["label"].shape == (TARGET_SIZE, TARGET_SIZE)


def test_preprocess_refuses_dangerous_out_dir_and_preserves_existing_on_bad_input(tmp_path: Path) -> None:
    acdc = tmp_path / "ACDC"
    (acdc / "training").mkdir(parents=True)

    # Refuses project root, acdc_dir itself, and parent of acdc_dir.
    for dangerous in (PROJECT_ROOT, acdc, tmp_path):
        with pytest.raises(ValueError):
            preprocess_acdc(acdc, dangerous, overwrite=True)

    # Existing out_dir must stay intact when inputs are invalid.
    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    sentinel = existing_out / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    with pytest.raises(ValueError):
        preprocess_acdc(acdc, existing_out, val_fraction=0.0, overwrite=True)
    assert sentinel.is_file()

    # Empty training directory (no Info.cfg) must raise before deleting existing_out.
    with pytest.raises(ValueError):
        preprocess_acdc(acdc, existing_out, val_fraction=0.2, overwrite=True)
    assert sentinel.is_file()

    # Missing training directory must raise before deleting existing_out.
    with pytest.raises(FileNotFoundError):
        preprocess_acdc(tmp_path / "no_acdc", existing_out, val_fraction=0.2, overwrite=True)
    assert sentinel.is_file()
