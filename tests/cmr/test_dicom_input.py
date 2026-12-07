"""Tests for DICOM and NIfTI cine input, ED/ES choice, the orientation guard, and privacy.

All data is synthetic. DICOM tests need the optional package pydicom (extra: dicom).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from cmr.data import dicom_io, sunnybrook
from cmr.data.phase_select import (
    TRANSFORMS,
    OrientationError,
    PhaseChoiceError,
    allowed_transforms,
    apply_transform,
    choose_ed_es,
    choose_orientation,
    is_mirror,
    stack_shape_check,
)
from cmr.data.volume_loader import default_case_id, load_cine
from cmr.pipeline import predict_case
from cmr.seg.infer import UNetPredictor
from cmr.seg.model import UNet
from cmr.utils.device import get_device_config

APEX = np.array([1.0, -1.0, -1.0]) / np.sqrt(3.0)
FAKE_NAME = "Zzyzx^Fakename"
FAKE_ID = "ID-7731-FAKE"
N_SLICES, N_PHASES, SIZE = 6, 10, 64


@pytest.fixture()
def pydicom_mod():
    return pytest.importorskip("pydicom")


def _write_dcm(pm, path: Path, *, pixels: np.ndarray | None, series_uid: str, study_uid: str, number: int,
               series_number: int, inst: int, pos: tuple[float, float, float], iop: list[float],
               trigger: float | None, spacing=(1.5, 1.5), name: str = FAKE_NAME, desc: str = "CINESAX") -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.PatientName = name
    ds.PatientID = FAKE_ID
    ds.PatientBirthDate = "19700101"
    ds.InstitutionName = "FakeHospitalName"
    ds.SeriesInstanceUID = series_uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesNumber = series_number
    ds.SeriesDescription = desc
    ds.InstanceNumber = inst
    ds.ImagePositionPatient = list(pos)
    ds.ImageOrientationPatient = iop
    ds.PixelSpacing = list(spacing)
    if trigger is not None:
        ds.TriggerTime = trigger
    assert pixels is not None
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def _frame(mirrored: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (row cosines, column cosines, normal). The normal points toward the base (n . apex < 0).

    A mirrored frame swaps rows and columns, so the normal points toward the apex.
    """
    n = -APEX
    row = np.cross(n, [0.0, 0.0, 1.0])
    row /= np.linalg.norm(row)
    col = np.cross(n, row)  # right-handed: row x col = n
    if mirrored:
        row, col = col, row
        n = np.cross(row, col)
    return row, col, n


def _write_sax(pm, folder: Path, *, study: str, series_uid: str, series_number: int, desc: str,
               mirrored: bool = False, skip_slice: int | None = None, name: str = FAKE_NAME,
               first_file_number: int = 1, short_slice: tuple[int, int, float] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    row, col, n = _frame(mirrored)
    count = first_file_number - 1
    for s_idx in range(N_SLICES):
        if s_idx == skip_slice:
            continue
        n_ph, shift = (N_PHASES, 0.0)
        if short_slice is not None and s_idx == short_slice[0]:
            n_ph, shift = short_slice[1], short_slice[2]
        for p in range(n_ph):
            img = np.full((SIZE, SIZE), s_idx * 100 + p, dtype=np.uint16)
            img[3, 10] = 5000  # marker at row 3, column 10
            count += 1
            ext = ".ima" if count == 1 else ""  # one Siemens-style name, others without extension
            fname = f"IM-0001-{count:04d}{ext}" if count <= 2 else f"IM-0001-{count:04d}.dcm"
            _write_dcm(
                pm, folder / fname, pixels=img, series_uid=series_uid, study_uid=study, number=count,
                series_number=series_number, inst=(N_PHASES - p) + 100 * s_idx,  # instance order reversed on purpose
                pos=tuple(8.0 * s_idx * n), iop=[*row, *col], trigger=40.0 * p + shift, name=name, desc=desc,
            )


def _make_study(pm, root: Path, *, skip_slice: int | None = None, name: str = FAKE_NAME,
                mirrored: bool = False, short_slice: tuple[int, int, float] | None = None) -> Path:
    """Folder with a short-axis cine, a long-axis series, a report object, and a junk file."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    root.mkdir(parents=True, exist_ok=True)
    study = generate_uid()
    sax_uid, lax_uid = generate_uid(), generate_uid()
    _write_sax(pm, root / "sax_series", study=study, series_uid=sax_uid, series_number=3, desc="CINESAX",
               mirrored=mirrored, skip_slice=skip_slice, name=name, short_slice=short_slice)
    row, col, n = _frame(mirrored)
    lax_dir = root / "lax_series"
    lax_dir.mkdir()
    for s_idx in range(3):  # long-axis planes: the normal is the column direction, so n_lax . apex = 0
        for p in range(N_PHASES):
            _write_dcm(
                pm, lax_dir / f"L{s_idx}_{p}.dcm", pixels=np.zeros((SIZE, SIZE)), series_uid=lax_uid,
                study_uid=study, number=0, series_number=4, inst=s_idx * 100 + p + 1,
                pos=tuple(5.0 * s_idx * col), iop=[*n, *row], trigger=40.0 * p, name=name, desc="CINELAX",
            )
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    sr = FileDataset(str(root / "report.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    sr.SOPClassUID = meta.MediaStorageSOPClassUID
    sr.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    sr.SeriesInstanceUID = generate_uid()
    sr.PatientName = name
    sr.save_as(str(root / "report.dcm"), enforce_file_format=True)
    (root / "notes.txt").write_text("not dicom")
    return root


# ---------------------------------------------------------------------------
# Catalogue, series choice, volume building
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _private_salt(tmp_path, monkeypatch):
    monkeypatch.setenv("CMR_CASE_ID_PRIVATE_DIR", str(tmp_path / "private"))


def test_catalogue_and_series_choice(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    cat = dicom_io.catalogue(study)
    assert len(cat.series) == 2
    assert cat.skipped == {"non_image_object": 1, "not_dicom": 1}
    sax = [s for s in cat.series if s.n_positions == N_SLICES][0]
    assert sax.n_phases == N_PHASES and sax.is_candidate
    assert sax.slice_step_mm == pytest.approx(8.0)
    assert sax.n_dot_apex == pytest.approx(-1.0) and dicom_io.mirror_needed(sax.n_dot_apex) is False
    lax = [s for s in cat.series if s.n_positions == 3][0]
    assert abs(lax.n_dot_apex) < 1e-6
    assert not lax.is_candidate and any("too_few_slice_positions" in r for r in lax.reject_reasons)
    choice = dicom_io.choose_series(cat)
    assert [c.uid for c in choice.candidates] == [sax.uid] and choice.notes == []
    with pytest.raises(dicom_io.NoCineSeriesError, match="not a short-axis cine candidate"):
        dicom_io.choose_series(cat, lax.label)
    assert dicom_io.choose_series(cat, sax.label).explicit


def test_mirrored_header_needs_a_mirror(pydicom_mod, tmp_path):
    cat = dicom_io.catalogue(_make_study(pydicom_mod, tmp_path / "m", mirrored=True))
    sax = [s for s in cat.series if s.n_positions == N_SLICES][0]
    assert sax.n_dot_apex == pytest.approx(1.0) and dicom_io.mirror_needed(sax.n_dot_apex) is True
    assert dicom_io.mirror_needed(0.1) is None and dicom_io.mirror_needed(None) is None


def test_error_messages_hide_uid_description_and_path(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "secret_folder_name")
    cat = dicom_io.catalogue(study)
    sax = [s for s in cat.series if s.n_positions == N_SLICES][0]
    with pytest.raises(dicom_io.NoCineSeriesError) as err:
        dicom_io.choose_series(cat, "s-nonexistent")
    text = str(err.value)
    assert sax.uid not in text and "CINESAX" not in text and "CINELAX" not in text
    assert sax.label in text
    with pytest.raises(FileNotFoundError) as err2:
        dicom_io.open_source(tmp_path / "secret_missing_name")
    assert "secret_missing_name" not in str(err2.value)


def test_geometry_prior_drops_a_long_axis_stack(pydicom_mod, tmp_path):
    """A long-axis stack with many positions has the right counts but a normal that is perpendicular to the apex."""
    study = _make_study(pydicom_mod, tmp_path / "study1")
    from pydicom.uid import generate_uid

    row, col, n = _frame()
    uid, study_uid = generate_uid(), pydicom_mod.dcmread(next((study / "sax_series").glob("*.dcm"))).StudyInstanceUID
    lax = study / "lax_stack"
    lax.mkdir()
    cnt = 0
    for s_idx in range(N_SLICES):
        for p in range(N_PHASES):
            cnt += 1
            _write_dcm(pydicom_mod, lax / f"A{cnt}.dcm", pixels=np.zeros((SIZE, SIZE)), series_uid=uid,
                       study_uid=study_uid, number=cnt, series_number=9, inst=cnt,
                       pos=tuple(8.0 * s_idx * col), iop=[*n, *row], trigger=40.0 * p, desc="CINESAX")
    cat = dicom_io.catalogue(study)
    assert len(cat.candidates()) == 2  # both pass the counts
    choice = dicom_io.choose_series(cat)
    assert len(choice.candidates) == 1 and abs(choice.candidates[0].n_dot_apex) > 0.99


def test_two_parallel_stacks_need_a_choice(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    from pydicom.uid import generate_uid

    first = pydicom_mod.dcmread(next((study / "sax_series").glob("*.dcm")))
    _write_sax(pydicom_mod, study / "second_sax", study=first.StudyInstanceUID, series_uid=generate_uid(),
               series_number=5, desc="CINESAX", first_file_number=500)
    with pytest.raises(dicom_io.NoCineSeriesError, match="--series"):
        load_cine(study)  # both look the same: the code must not guess
    second = next(s for s in dicom_io.catalogue(study).series if s.series_number == 5)
    assert load_cine(study, series=second.label).data.shape[2] == N_SLICES


def test_description_is_only_a_weak_tie_break(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    from pydicom.uid import generate_uid

    first = pydicom_mod.dcmread(next((study / "sax_series").glob("*.dcm")))
    _write_sax(pydicom_mod, study / "second_sax", study=first.StudyInstanceUID, series_uid=generate_uid(),
               series_number=5, desc="", first_file_number=500)
    vol = load_cine(study)  # exactly one candidate names a short-axis cine
    assert "series_chosen_with_description_hint" in vol.warnings
    for f in (study / "sax_series").iterdir():  # now the named one is a perfusion protocol
        ds = pydicom_mod.dcmread(f)
        ds.SeriesDescription = "PERF_SAX"
        ds.save_as(f)
    with pytest.raises(dicom_io.NoCineSeriesError, match="--series"):
        load_cine(study)


def test_volume_sorting_axes_and_spacing(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    vol = load_cine(study)
    assert vol.data.shape == (SIZE, SIZE, N_SLICES, N_PHASES)
    assert vol.case_id.startswith("case-") and "study1" not in vol.case_id  # DICOM ids are always hashed
    assert load_cine(study, case_id="mycase").case_id == "mycase"
    for k in range(N_SLICES):
        for t in range(N_PHASES):
            assert vol.data[0, 0, k, t] == k * 100 + t  # slices by position, phases by TriggerTime
    assert vol.data[10, 3, 0, 0] == 5000  # i = column, j = row
    assert vol.spacing_mm == pytest.approx((1.5, 1.5, 8.0))
    assert vol.affine[0, 0] == pytest.approx(-1.5) and vol.affine[2, 2] == pytest.approx(8.0)


def test_single_file_input_uses_its_series(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    one = next((study / "sax_series").glob("*.dcm"))
    assert load_cine(one).data.shape[2] == N_SLICES


def test_missing_slice_is_rejected(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "gap", skip_slice=2)
    with pytest.raises(dicom_io.VolumeBuildError, match="Missing slice"):
        load_cine(study)


def test_mixed_pixel_spacing_is_rejected(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "mixed")
    victim = sorted((study / "sax_series").glob("*.dcm"))[5]
    ds = pydicom_mod.dcmread(victim)
    ds.PixelSpacing = [2.0, 2.0]
    ds.save_as(victim)
    with pytest.raises(dicom_io.NoCineSeriesError, match="mixed_pixel_spacing"):
        load_cine(study)


def test_uneven_phase_counts_are_truncated_only_when_trigger_times_agree(pydicom_mod, tmp_path):
    ok = _make_study(pydicom_mod, tmp_path / "aligned", short_slice=(2, 8, 0.0))
    vol = load_cine(ok)
    assert vol.data.shape[3] == 8
    assert "phase_count_truncated(8_of_10_phases_kept)" in vol.warnings
    assert vol.series_summary["phase_truncation"]["kept"] == 8
    bad = _make_study(pydicom_mod, tmp_path / "shifted", short_slice=(2, 8, 30.0))  # 30 ms > half of 40 ms
    with pytest.raises(dicom_io.VolumeBuildError, match="TriggerTime points differ"):
        load_cine(bad)


@pytest.mark.parametrize("cos, expected", [(0.33, None), (-0.33, None), (0.577, None), (-0.577, None),
                                           (0.6, True), (-0.6, False), (0.9, True), (-0.9, False)])
def test_header_decides_the_mirror_only_for_a_clear_axis(cos, expected):
    assert dicom_io.mirror_needed(cos) is expected


def test_single_file_sibling_scan_has_a_cap(pydicom_mod, tmp_path, monkeypatch):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    monkeypatch.setattr(dicom_io, "MAX_FILES", 5)
    with pytest.raises(ValueError, match="Too many files"):
        dicom_io.open_catalogue(next((study / "sax_series").glob("*.dcm")))


def test_perfusion_like_trigger_span_is_not_a_cine(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "perf")
    for f in (study / "sax_series").iterdir():
        ds = pydicom_mod.dcmread(f)
        ds.TriggerTime = float(ds.TriggerTime) * 200.0  # spans 72 s instead of 0.4 s
        ds.save_as(f)
    with pytest.raises(dicom_io.NoCineSeriesError, match="not_cine_trigger_span"):
        load_cine(study)


def test_zip_input(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    good = tmp_path / "study1.zip"
    with zipfile.ZipFile(good, "w") as zf:
        for f in sorted(study.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(tmp_path).as_posix())
    vol = load_cine(good)
    assert vol.data.shape == (SIZE, SIZE, N_SLICES, N_PHASES)


# These tests do not need pydicom: they only touch the safe-path, size and count rules.


def test_unsafe_zip_member_is_rejected(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil_member_name.dcm", b"x")
    with pytest.raises(dicom_io.UnsafePathError) as err:
        dicom_io.open_source(bad)
    assert "evil_member_name" not in str(err.value)


@pytest.mark.parametrize("name", ["/abs/x.dcm", "a/../../x.dcm", "a\\b.dcm", "C:/x.dcm", ""])
def test_safe_member_name_rejects(name):
    with pytest.raises(dicom_io.UnsafePathError):
        dicom_io.safe_member_name(name)
    assert dicom_io.safe_member_name("a/./b//c.dcm") == "a/b/c.dcm"


def test_folder_walk_ignores_symlinks_and_hidden_files(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "real.dcm").write_bytes(b"x")
    (folder / ".hidden.dcm").write_bytes(b"x")
    outside = tmp_path / "outside.dcm"
    outside.write_bytes(b"x")
    (folder / "link.dcm").symlink_to(outside)
    (folder / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    with dicom_io.open_source(folder) as src:
        assert src.refs == ["real.dcm"]


def test_file_count_and_size_limits(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    for i in range(4):
        (folder / f"a{i}.dcm").write_bytes(b"x" * 20)
    monkeypatch.setattr(dicom_io, "MAX_FILES", 3)
    with pytest.raises(ValueError, match="Too many files"):
        dicom_io.open_source(folder)
    monkeypatch.setattr(dicom_io, "MAX_FILES", 100)
    monkeypatch.setattr(dicom_io, "MAX_FILE_BYTES", 10)
    with dicom_io.open_source(folder) as src:
        assert src.size("a0.dcm") == 20
        with pytest.raises(ValueError, match="larger than the limit"):
            src.read_bytes("a0.dcm")
    monkeypatch.setattr(dicom_io, "MAX_FILE_BYTES", 10_000)
    zpath = tmp_path / "z.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for i in range(4):
            zf.writestr(f"a{i}.dcm", b"x")
    monkeypatch.setattr(dicom_io, "MAX_FILES", 3)
    with pytest.raises(ValueError, match="too large"):
        dicom_io.open_source(zpath)


def test_case_id_is_a_salted_hash_for_dicom(tmp_path):
    odd = tmp_path / "Doe John 1970"
    odd.mkdir()
    cid = default_case_id(odd, dicom=True)
    assert cid.startswith("case-") and "Doe" not in cid
    assert default_case_id(odd, dicom=True) == cid  # stable: the salt is kept in a private file

    safe = tmp_path / "scd0001"
    safe.mkdir()
    assert default_case_id(safe, dicom=True).startswith("case-")  # even safe names are not kept
    assert default_case_id(tmp_path / "scd0001.nii.gz") == "scd0001"  # NIfTI keeps a safe name
    salt = tmp_path / "private" / "salt.key"
    assert salt.stat().st_mode & 0o077 == 0
    salt.write_text("")
    with pytest.raises(ValueError, match="empty or too short"):
        default_case_id(odd, dicom=True)


# ---------------------------------------------------------------------------
# NIfTI input
# ---------------------------------------------------------------------------


def test_nifti_3d_and_4d(tmp_path):
    aff = np.diag([1.5, 1.5, 8.0, 1.0])
    img4 = nib.Nifti1Image(np.random.rand(8, 8, 3, 4).astype(np.float32), aff)
    img4.header.set_xyzt_units("mm")
    nib.save(img4, str(tmp_path / "c4d.nii.gz"))
    img3 = nib.Nifti1Image(np.random.rand(8, 8, 3).astype(np.float32), aff)
    img3.header.set_xyzt_units("mm")
    nib.save(img3, str(tmp_path / "c3d.nii"))
    v4, v3 = load_cine(tmp_path / "c4d.nii.gz"), load_cine(tmp_path / "c3d.nii")
    assert v4.data.shape == (8, 8, 3, 4) and v4.source_kind == "nifti"
    assert v3.data.shape == (8, 8, 3, 1) and "single_phase_input" in v3.warnings
    assert v4.spacing_mm == pytest.approx((1.5, 1.5, 8.0))


# ---------------------------------------------------------------------------
# ED and ES
# ---------------------------------------------------------------------------


def test_ed_es_choice_from_volume_curve():
    curve = np.array([100, 92, 75, 55, 40, 45, 60, 78, 90, 99], dtype=float)
    c = choose_ed_es(curve)
    assert (c.ed, c.es, c.source, c.reliable) == (0, 4, "auto", True)
    assert c.es_ed_ratio == pytest.approx(0.4)
    with pytest.raises(PhaseChoiceError, match="not reliable"):
        choose_ed_es(np.full(10, 80.0) + np.arange(10) * 0.5)  # ratio near 1
    with pytest.raises(PhaseChoiceError, match="not reliable"):
        choose_ed_es(curve[:6])  # fewer than 8 phases
    flat = np.full(10, 80.0)
    hint = choose_ed_es(flat, ed=2, es=6)
    assert (hint.ed, hint.es, hint.source) == (2, 6, "user")
    soft = choose_ed_es(flat, strict=False)
    assert not soft.reliable
    one = choose_ed_es(np.array([50.0]))
    assert one.ed == 0 and one.es is None and one.source == "single_phase"
    with pytest.raises(PhaseChoiceError):
        choose_ed_es(curve, ed=1, es=1)
    with pytest.raises(PhaseChoiceError):
        choose_ed_es(curve, ed=0, es=20)


# ---------------------------------------------------------------------------
# Orientation guard
# ---------------------------------------------------------------------------


class _AnatomyStub(nn.Module):
    """Segments by gray level (bg 0, RV 100, myo 200, LV 300) and is sure only for one RV direction."""

    def __init__(self, canonical_deg: float = 154.0) -> None:
        super().__init__()
        self.canonical_deg = canonical_deg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = (x - x.min()) / (x.max() - x.min() + 1e-9)
        cls = (t > 1 / 6).long() + (t > 0.5).long() + (t > 5 / 6).long()  # 0..3
        out = torch.zeros(x.shape[0], 4, *x.shape[2:])
        for b in range(x.shape[0]):
            lab = cls[b, 0]
            scale = 2.0
            lv, rv = (lab == 3).nonzero().float(), (lab == 1).nonzero().float()
            if len(lv) and len(rv):
                v = rv.mean(0) - lv.mean(0)
                ang = float(torch.rad2deg(torch.atan2(v[1], v[0]))) % 360.0
                if abs(ang - self.canonical_deg) < 25.0:
                    scale = 8.0
            out[b] = torch.nn.functional.one_hot(lab, 4).permute(2, 0, 1).float() * scale
        return out


def _canonical_heart(angle_deg: float = 154.0) -> np.ndarray:
    ii, jj = np.indices((SIZE, SIZE)).astype(float)
    cx = cy = 32.0
    rv_c = (cx + 20 * np.cos(np.radians(angle_deg)), cy + 20 * np.sin(np.radians(angle_deg)))
    img = np.zeros((SIZE, SIZE), dtype=np.float32)
    img[np.hypot(ii - rv_c[0], jj - rv_c[1]) <= 7] = 100
    img[np.hypot(ii - cx, jj - cy) <= 11] = 200
    img[np.hypot(ii - cx, jj - cy) <= 6] = 300
    return np.repeat(np.repeat(img[:, :, None, None], 5, axis=2), 4, axis=3)


def _stub_predictor(canonical_deg: float = 154.0) -> SimpleNamespace:
    return SimpleNamespace(
        model=_AnatomyStub(canonical_deg).eval(), slice_context=1, batch_size=8,
        device_cfg=SimpleNamespace(device=torch.device("cpu")),
    )


@pytest.mark.parametrize("canonical_deg", [140.0, 200.0])
@pytest.mark.parametrize("scan_t", TRANSFORMS)
def test_orientation_guard_recovers_transform(scan_t, canonical_deg):
    """The model-only search (mirror unknown) recovers the transform for two different canonical angles."""
    canonical = _canonical_heart(canonical_deg)
    scan = apply_transform(canonical, scan_t)
    chosen, scores = choose_orientation(_stub_predictor(canonical_deg), scan, (1.25, 1.25, 8.0))
    assert np.array_equal(apply_transform(scan, chosen), canonical)
    assert any(s.valid for s in scores)


def test_allowed_transforms_split_into_rotations_and_mirrors():
    rot, mir = allowed_transforms(False), allowed_transforms(True)
    assert len(rot) == 4 and len(mir) == 4 and len(allowed_transforms(None)) == 8
    assert not any(is_mirror(t) for t in rot) and all(is_mirror(t) for t in mir)


@pytest.mark.parametrize("scan_t", TRANSFORMS)
def test_header_decides_the_mirror(scan_t):
    """With the mirror fixed by the header, the search keeps that parity, whatever the model prefers."""
    canonical = _canonical_heart(154.0)
    scan = apply_transform(canonical, scan_t)
    stub = _stub_predictor(154.0)
    # The needed mirror is the parity that brings the scan back to the canonical heart.
    needed = is_mirror(scan_t)
    chosen, _ = choose_orientation(stub, scan, (1.25, 1.25, 8.0), mirror=needed)
    assert is_mirror(chosen) == needed and np.array_equal(apply_transform(scan, chosen), canonical)
    # With the other parity forced (a wrong header), the result is a mirror image, never the canonical one.
    try:
        wrong, _ = choose_orientation(stub, scan, (1.25, 1.25, 8.0), mirror=not needed)
    except OrientationError:
        return
    assert is_mirror(wrong) != needed and not np.array_equal(apply_transform(scan, wrong), canonical)


def test_stack_shape_check_uses_roundness_only():
    ii, jj = np.indices((64, 64))

    def stack(radii, ecc=1.0):
        out = np.zeros((len(radii), 64, 64), dtype=np.uint8)
        for k, r in enumerate(radii):
            out[k][((ii - 32) / (r * ecc)) ** 2 + ((jj - 32) / r) ** 2 <= 1] = 3
        return out

    assert stack_shape_check(stack([12, 11, 10, 9, 8, 6, 5]))[0]  # round LV, area shrinks to the apex
    assert stack_shape_check(stack([6, 9, 12, 12, 9, 6, 4]))[0]  # area rises and falls: allowed (real stacks do)
    assert not stack_shape_check(stack([12, 11, 10, 9, 8, 6, 5], ecc=2.0))[0]  # long thin cavity
    assert not stack_shape_check(stack([12, 11]))[0]  # too few slices


def test_orientation_guard_stops_without_heart():
    blank = np.zeros((SIZE, SIZE, 5, 4), dtype=np.float32)
    blank[:5, :5] = 1.0
    with pytest.raises(OrientationError, match="No in-plane orientation") as err:
        choose_orientation(_stub_predictor(), blank, (1.25, 1.25, 8.0))
    assert "--orientation-guard off" in str(err.value)


# ---------------------------------------------------------------------------
# Sunnybrook contours
# ---------------------------------------------------------------------------


def test_sunnybrook_reader_and_rasterizer():
    ang = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    endo = np.column_stack([20 + 5 * np.cos(ang), 24 + 5 * np.sin(ang)])
    epi = np.column_stack([20 + 9 * np.cos(ang), 24 + 9 * np.sin(ang)])
    text = "\n".join(f"{x:.2f} {y:.2f}" for x, y in endo)
    assert parse_ok(text, endo)
    cav, myo = sunnybrook.rasterize_labels(endo, epi, (48, 48))
    assert cav[20, 24] and not cav[20, 40] and myo[20, 31] and not myo[20, 24]
    assert sunnybrook.dice(cav, cav) == 1.0 and sunnybrook.dice(cav, ~cav) == 0.0
    assert sunnybrook.parse_contour_name("IM-0001-0048-icontour-manual.txt") == (48, "i")
    assert sunnybrook.parse_contour_name("IM-0001-0048-p1contour-manual.txt") is None
    assert sunnybrook.contour_folder_name("SC-HF-NI-3") == "SC-HF-NI-03"
    assert sunnybrook.contour_folder_name("SC-N-40") == "SC-N-40"


def parse_ok(text: str, ref: np.ndarray) -> bool:
    return bool(np.allclose(sunnybrook.parse_contour_text(text), ref, atol=0.01))


# ---------------------------------------------------------------------------
# Whole pipeline and privacy
# ---------------------------------------------------------------------------


def test_predict_case_on_dicom_writes_no_identifying_tags(pydicom_mod, tmp_path):
    study = _make_study(pydicom_mod, tmp_path / "study1")
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    predictor = UNetPredictor(model=model, device_cfg=get_device_config("cpu"))
    out = tmp_path / "out"
    payload = predict_case(
        study, predictor=predictor, out_dir=out, ed_frame=1, es_frame=5,
        orientation_guard="off", device_cfg=get_device_config("cpu"),
    )
    assert payload["case_id"].startswith("case-")
    meta = payload["metadata"]
    assert (meta["ed_frame"], meta["es_frame"], meta["source_kind"]) == (1, 5, "dicom")
    assert meta["phase_choice"]["source"] == "user" and meta["orientation"]["applied_transform"] == "identity"
    assert meta["orientation"]["handedness"]["n_dot_apex"] == pytest.approx(-1.0, abs=1e-3)
    assert payload["qc"]["aha_orientation"] == "unverified"  # guard off: nothing checked the orientation
    assert {p.name for p in out.iterdir()} == {
        "case.json", "clinical_metrics.csv", "disease_candidates.csv", "aha17.png", "mask_overlay.png", "mask.nii.gz",
    }
    series_uid = pydicom_mod.dcmread(next((study / "sax_series").glob("*.dcm"))).SeriesInstanceUID
    banned = [FAKE_NAME, "Zzyzx", "Fakename", FAKE_ID, "19700101", "FakeHospitalName", str(series_uid),
              "CINESAX", "CINELAX", "study1", "sax_series"]
    for f in out.iterdir():
        raw = f.read_bytes()
        if f.suffix == ".gz":
            raw = gzip.decompress(raw)
        text = raw.decode("latin-1")
        for word in banned:
            assert word not in text, f"{word} leaked into {f.name}"
    json.loads((out / "case.json").read_text())


def test_single_phase_nifti_keeps_es_metrics_empty(tmp_path):
    ii, jj = np.indices((48, 48)).astype(float)
    sl = np.zeros((48, 48), dtype=np.float32)
    sl[np.hypot(ii - 24, jj - 24) <= 12] = 200
    sl[np.hypot(ii - 24, jj - 24) <= 6] = 300
    img = nib.Nifti1Image(np.repeat(sl[:, :, None], 4, axis=2), np.diag([1.5, 1.5, 8.0, 1.0]))
    img.header.set_xyzt_units("mm")
    nib.save(img, str(tmp_path / "one_phase.nii.gz"))
    predictor = UNetPredictor(model=UNet(n_channels=1, n_classes=4, init_features=4), device_cfg=get_device_config("cpu"))
    payload = predict_case(tmp_path / "one_phase.nii.gz", predictor=predictor, out_dir=tmp_path / "o", device_cfg=get_device_config("cpu"))
    assert payload["metadata"]["es_frame"] is None
    assert payload["clinical_metrics"]["lv_esv_ml"]["value"] is None
    assert payload["clinical_metrics"]["lv_ef_pct"]["value"] is None
