"""Scrubs and verifies NIfTI headers."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import secrets
from typing import Iterator
import warnings

import nibabel as nib
import numpy as np

# "data_type" is a NIfTI-1 field; "unused_str" is the NIfTI-2 trailing string field.
NIFTI_TEXT_FIELDS = ("descrip", "aux_file", "db_name", "intent_name", "data_type", "unused_str")


@contextmanager
def _quiet_nibabel() -> Iterator[None]:
    """Keeps nibabel warnings and log lines off the screen. They can show header text."""
    # Child loggers such as "nibabel.global" have their own handlers, so a flag on
    # the parent logger is not sufficient. Disable all logging for this block.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            yield
    finally:
        logging.disable(previous)


def _field_text(header: nib.Nifti1Header | nib.Nifti2Header, field: str) -> str:
    """Decodes a NIfTI header byte field and strip null bytes."""
    if field not in header:
        return ""
    raw = header[field].tobytes()
    # Inspects the full field: text after a first NUL byte ("\x00Jane") also counts.
    return raw.replace(b"\x00", b"").decode("latin-1", errors="ignore").strip()


def deid_nifti_file(
    src_path: Path,
    dst_path: Path | None,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Copies NIfTI pixel data into a fresh header without text fields or extensions."""
    with _quiet_nibabel():
        return _deid_nifti_file(src_path, dst_path, dry_run=dry_run)


def check_nifti_file(path: Path) -> dict[str, int]:
    """Checks a NIfTI file for header text or extensions. A truncated file raises."""
    with _quiet_nibabel():
        return _check_nifti_file(path)


def _deid_nifti_file(
    src_path: Path,
    dst_path: Path | None,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Copies NIfTI pixel data into a fresh header without text fields or extensions."""
    img = nib.load(str(src_path))
    header = img.header
    counts: dict[str, int] = {}

    for field in NIFTI_TEXT_FIELDS:
        if _field_text(header, field):
            counts["nifti_header_text"] = counts.get("nifti_header_text", 0) + 1
    ext_count = len(header.extensions)
    if ext_count > 0:
        counts["nifti_header_extension"] = ext_count

    if hasattr(img.dataobj, "get_unscaled"):
        data = np.asarray(img.dataobj.get_unscaled())
    else:
        data = np.asanyarray(img.dataobj)

    orig_dtype = img.get_data_dtype()
    if data.dtype != orig_dtype:
        data = data.astype(orig_dtype, copy=False)

    img_cls = nib.Nifti2Image if isinstance(img, nib.Nifti2Image) else nib.Nifti1Image
    clean_img = img_cls(data, affine=img.affine.copy())
    new_hdr = clean_img.header
    new_hdr.set_data_dtype(orig_dtype)
    new_hdr.set_zooms(header.get_zooms())

    sform, scode = img.get_sform(coded=True)
    if sform is not None:
        new_hdr.set_sform(sform.copy(), code=int(scode))
    qform, qcode = img.get_qform(coded=True)
    if qform is not None:
        new_hdr.set_qform(qform.copy(), code=int(qcode))
    new_hdr.set_xyzt_units(*header.get_xyzt_units())

    slope, inter = header.get_slope_inter()
    if slope is not None or inter is not None:
        new_hdr.set_slope_inter(slope, inter)

    for field in NIFTI_TEXT_FIELDS:
        if field in new_hdr:
            new_hdr[field] = b""
    new_hdr.extensions.clear()

    if not dry_run and dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = ".nii.gz" if dst_path.name.lower().endswith(".nii.gz") else ".nii"
        tmp_path = dst_path.parent / f".tmp-{secrets.token_hex(6)}{suffix}"
        try:
            nib.save(clean_img, str(tmp_path))
            os.replace(tmp_path, dst_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return counts


def _check_nifti_file(path: Path) -> dict[str, int]:
    img = nib.load(str(path))
    # Reads all voxels: a truncated file raises here and the caller reports it.
    np.asanyarray(img.dataobj)
    header = img.header
    counts: dict[str, int] = {}

    for field in NIFTI_TEXT_FIELDS:
        if _field_text(header, field):
            counts["nifti_header_text"] = counts.get("nifti_header_text", 0) + 1
    if len(header.extensions) > 0:
        counts["nifti_header_extension"] = len(header.extensions)
    return counts
