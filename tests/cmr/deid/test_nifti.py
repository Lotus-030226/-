"""Tests for NIfTI header scrubbing and spatial preservation."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from cmr.deid.nifti import check_nifti_file, deid_nifti_file


def test_nifti_scrubs_header_text_and_extensions_and_keeps_geometry(tmp_path: Path) -> None:
    """Clear text fields and extensions while preserving spacing, affine, and dtype."""
    data = np.arange(2 * 3 * 4, dtype=np.int16).reshape((2, 3, 4))
    affine = np.array(
        [
            [1.25, 0.0, 0.0, -10.0],
            [0.0, 1.5, 0.0, -20.0],
            [0.0, 0.0, 8.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    img = nib.Nifti1Image(data, affine)
    img.header.set_data_dtype(np.int16)
    img.header.set_zooms((1.25, 1.5, 8.0))
    img.header["descrip"] = b"Patient SecretMarker999"
    img.header["aux_file"] = b"aux_SecretMarker999"
    img.header["db_name"] = b"db_SecretMarker999"
    img.header["intent_name"] = b"intent_Secret"
    img.header.extensions.append(nib.nifti1.Nifti1Extension("comment", b"ext SecretMarker999"))

    src = tmp_path / "patient_SecretMarker999.nii.gz"
    dst = tmp_path / "FL_abcdef012345.nii.gz"
    nib.save(img, str(src))

    pre_hits = check_nifti_file(src)
    assert pre_hits["nifti_header_text"] == 4
    assert pre_hits["nifti_header_extension"] == 1

    counts = deid_nifti_file(src, dst)
    assert counts["nifti_header_text"] == 4
    assert counts["nifti_header_extension"] == 1
    assert check_nifti_file(dst) == {}

    out_img = nib.load(str(dst))
    assert out_img.get_data_dtype() == np.int16
    assert np.allclose(out_img.affine, affine)
    assert np.allclose(out_img.header.get_zooms(), (1.25, 1.5, 8.0))
    assert np.array_equal(np.asarray(out_img.dataobj), data)
    assert len(out_img.header.extensions) == 0
    for field in ("descrip", "aux_file", "db_name", "intent_name"):
        assert out_img.header[field].tobytes().strip(b"\x00") == b""


def test_check_reads_voxels_and_data_type_field(tmp_path: Path) -> None:
    """Review 2: check fails on a truncated NIfTI and finds text in data_type."""
    import pytest

    img = nib.Nifti1Image(np.arange(64, dtype=np.int16).reshape((4, 4, 4)), np.eye(4))
    img.header["data_type"] = b"JaneDoe"
    src = tmp_path / "in.nii"
    nib.save(img, str(src))
    assert check_nifti_file(src).get("nifti_header_text") == 1
    dst = tmp_path / "out.nii"
    deid_nifti_file(src, dst)
    assert check_nifti_file(dst) == {}
    assert b"JaneDoe" not in dst.read_bytes()

    cut = tmp_path / "cut.nii"
    cut.write_bytes(src.read_bytes()[:-40])
    with pytest.raises(Exception):
        check_nifti_file(cut)


def test_nifti_warnings_are_not_printed(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    """Review 2: a nibabel warning with header text does not reach stderr."""
    import warnings

    import cmr.deid.nifti as nifti_mod

    marker = "NIIWARN3131"
    src = tmp_path / "in.nii"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), str(src))
    real_load = nifti_mod.nib.load

    def _warning_load(path):
        warnings.warn(f"header {marker}", UserWarning)
        return real_load(path)

    monkeypatch.setattr(nifti_mod.nib, "load", _warning_load)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        deid_nifti_file(src, tmp_path / "out.nii")
        check_nifti_file(src)
    cap = capsys.readouterr()
    assert marker not in cap.out + cap.err


def test_nifti2_unused_str_is_checked_and_cleared(tmp_path: Path) -> None:
    """Review 3: the NIfTI-2 trailing string field is a header text field."""
    img = nib.Nifti2Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    img.header["unused_str"] = b"JaneDoe8812"
    src = tmp_path / "in.nii"
    nib.save(img, str(src))
    assert b"JaneDoe8812" in src.read_bytes()
    assert check_nifti_file(src).get("nifti_header_text") == 1
    dst = tmp_path / "out.nii"
    deid_nifti_file(src, dst)
    assert b"JaneDoe8812" not in dst.read_bytes()
    assert check_nifti_file(dst) == {}


def test_nibabel_child_logger_output_is_hidden(tmp_path: Path, monkeypatch) -> None:
    """Review 3 suggestion: "nibabel.global" has its own handler; its lines stay hidden."""
    import io
    import logging

    import cmr.deid.nifti as nifti_mod

    marker = "NIBLOG5151"
    src = tmp_path / "in.nii"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), str(src))
    # Stand in for the stderr handler that nibabel puts on its child logger.
    stream = io.StringIO()
    child = logging.getLogger("nibabel.global")
    handler = logging.StreamHandler(stream)
    child.addHandler(handler)
    real_load = nifti_mod.nib.load

    def _logging_load(path):
        child.error("header %s", marker)
        return real_load(path)

    monkeypatch.setattr(nifti_mod.nib, "load", _logging_load)
    try:
        check_nifti_file(src)
        deid_nifti_file(src, tmp_path / "out.nii")
    finally:
        child.removeHandler(handler)
    assert marker not in stream.getvalue()


def test_text_after_a_nul_byte_is_found(tmp_path: Path) -> None:
    """Review 4 suggestion: "\\x00Jane" in a header text field is a hit."""
    img = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    img.header["descrip"] = b"\x00JaneHidden"
    src = tmp_path / "in.nii"
    nib.save(img, str(src))
    assert check_nifti_file(src).get("nifti_header_text") == 1
    deid_nifti_file(src, tmp_path / "out.nii")
    assert b"JaneHidden" not in (tmp_path / "out.nii").read_bytes()
