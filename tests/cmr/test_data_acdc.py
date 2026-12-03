"""Unit tests for cmr.data.acdc Info.cfg and NIfTI helpers."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from cmr.data.acdc import (
    ACDC_PLACEHOLDER_SFORM,
    canonical_label,
    find_patient_dir,
    load_nifti_volume,
    read_patient_group,
    read_patient_metadata,
    save_nifti_mask,
)


def test_canonical_label_maps_arv_to_rv() -> None:
    assert canonical_label("ARV") == "RV"
    assert canonical_label("NOR") == "NOR"
    with pytest.raises(ValueError):
        canonical_label("INVALID")


def test_read_patient_metadata_excludes_group(tmp_path: Path) -> None:
    pdir = tmp_path / "patient001"
    pdir.mkdir()
    (pdir / "Info.cfg").write_text(
        "ED: 1\nES: 12\nGroup: ARV\nHeight: 175.0\nNbFrame: 30\nWeight: 70.0\n",
        encoding="utf-8",
    )
    meta = read_patient_metadata(pdir)
    assert meta.patient_id == "patient001"
    assert meta.ed_frame == 1
    assert meta.es_frame == 12
    assert meta.height_cm == 175.0
    assert meta.weight_kg == 70.0
    assert not hasattr(meta, "group")
    assert read_patient_group(pdir) == "RV"


def test_acdc_placeholder_sform_resolved_from_pixdim(tmp_path: Path) -> None:
    arr = np.zeros((16, 16, 4), dtype=np.int16)
    img = nib.Nifti1Image(arr, ACDC_PLACEHOLDER_SFORM)
    img.set_qform(None, code=0)
    img.set_sform(ACDC_PLACEHOLDER_SFORM, code=2)
    img.header.set_zooms((1.5, 1.5, 10.0))
    img.header.set_xyzt_units("unknown")
    path = tmp_path / "acdc_placeholder.nii.gz"
    nib.save(img, str(path))

    vol = load_nifti_volume(path, is_mask=False)
    assert vol.grid_policy == "acdc_placeholder_sform_pixdim"
    assert vol.spacing_mm == pytest.approx((1.5, 1.5, 10.0))
    assert np.allclose(vol.affine, np.diag([-1.5, -1.5, 10.0, 1.0]))


def test_save_nifti_mask_roundtrip(tmp_path: Path) -> None:
    mask = np.zeros((12, 12, 3, 2), dtype=np.uint8)
    mask[4:8, 4:8, 1, 0] = 3
    mask[5:7, 5:7, 1, 1] = 2
    affine = np.diag([1.25, 1.25, 8.0, 1.0])
    out = save_nifti_mask(mask, affine, tmp_path / "mask.nii.gz")
    loaded = nib.load(str(out))
    assert loaded.header.get_xyzt_units()[0] == "mm"
    assert np.array_equal(np.asarray(loaded.dataobj), mask)
    assert np.allclose(loaded.affine, affine)


def test_find_patient_dir_rejects_path_traversal_ids(tmp_path: Path) -> None:
    acdc = tmp_path / "ACDC"
    (acdc / "testing" / "patient101").mkdir(parents=True)
    assert find_patient_dir("patient101", acdc_dir=acdc) == (acdc / "testing" / "patient101").resolve()

    for bad_id in ("../patient101", "testing/patient101", "patient..101", "a/b"):
        with pytest.raises(ValueError):
            find_patient_dir(bad_id, acdc_dir=acdc)
