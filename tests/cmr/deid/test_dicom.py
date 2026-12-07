"""Tests DICOM confidentiality profile de-identification."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from cmr.deid.dicom import DicomIntegrityError, check_dicom_file, deid_dicom_file
from cmr.deid.rules import DICOM_REVIEW_PIXEL_TEXT
from cmr.deid.tokens import TokenStore


def _make_synthetic_dicom(
    path: Path,
    *,
    patient_name: str = "Jane Sample",
    patient_id: str = "88776655",
    study_uid: str = "1.2.999.100.1",
    series_uid: str = "1.2.999.100.1.1",
    sop_uid: str = "1.2.999.100.1.1.1",
    frame_uid: str = "1.2.999.100.99",
    study_date: str = "20260110",
    series_date: str = "20260125",
    study_time: str = "091500",
    instance_number: int = 1,
    modality: str = "MR",
    burned_in: str = "NO",
    marker: str = "DCM_MARKER_8812",
    mutate: Callable[[Any], None] | None = None,
) -> Path:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence as DicomSequence
    from pydicom.uid import ExplicitVRLittleEndian

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"
    file_meta.SourceApplicationEntityTitle = f"SRC_{marker}"

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid

    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19720518"
    ds.PatientBirthTime = "083000"
    ds.PatientSex = f"Female {marker}"
    ds.PatientAge = "054Y"
    ds.PatientAddress = f"123 Main St {marker}"
    ds.PatientTelephoneNumbers = "0912-345-678"
    ds.PatientComments = f"Note {marker}"

    ds.InstitutionName = f"Test Hospital {marker}"
    ds.InstitutionAddress = f"Hospital Ave {marker}"
    ds.InstitutionalDepartmentName = f"Cardiology {marker}"
    ds.StationName = f"MR_STATION_{marker}"
    ds.DeviceSerialNumber = f"SN-{marker}"

    ds.ReferringPhysicianName = f"Dr^Ref^{marker}"
    ds.PerformingPhysicianName = f"Dr^Perf^{marker}"
    ds.OperatorsName = f"Tech^Op^{marker}"

    ds.AccessionNumber = f"ACC-{marker}"
    ds.StudyID = f"ST-{marker}"
    ds.StudyDescription = f"Cardiac MRI {marker}"
    ds.SeriesDescription = f"Cine SAX {marker}"
    ds.ImageComments = f"Comment {marker}"

    ds.StudyDate = study_date
    ds.SeriesDate = series_date
    ds.StudyTime = study_time
    ds.InstanceNumber = instance_number
    ds.Modality = modality
    ds.BurnedInAnnotation = burned_in

    # Adds a nested sequence with a PN tag, a private tag, and a referenced UID.
    seq_item = Dataset()
    seq_item.PersonName = f"Nested^Person^{marker}"
    # Adds a person name tag that is not in the removal list. It must still go (VR PN).
    seq_item.add_new((0x4008, 0x0114), "PN", f"Other^Person^{marker}")
    seq_item.ReferencedSOPInstanceUID = sop_uid
    seq_item.add_new((0x0011, 0x0010), "LO", "PRIVATE_CREATOR")
    seq_item.add_new((0x0011, 0x1001), "LO", f"nested_private_{marker}")
    ds.ReferencedStudySequence = DicomSequence([seq_item])

    # Adds a top-level private tag and a 60xx overlay tag.
    ds.add_new((0x0009, 0x0010), "LO", "PRIVATE_TOP")
    ds.add_new((0x0009, 0x1001), "LO", f"top_private_{marker}")
    ds.add_new((0x6000, 0x0010), "US", 4)
    ds.add_new((0x6000, 0x0022), "LO", f"overlay_{marker}")

    # Creates a small synthetic pixel array.
    pixels = np.arange(16, dtype=np.uint16).reshape((4, 4))
    ds.Rows = 4
    ds.Columns = 4
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()

    if mutate is not None:
        mutate(ds)

    try:
        pydicom.dcmwrite(str(path), ds, enforce_file_format=True)
    except TypeError:
        pydicom.dcmwrite(str(path), ds, write_like_original=False)
    return path


def test_dicom_full_scrub_dates_uids_and_nested_tags(tmp_path: Path) -> None:
    """Scrubs all PHI tags, nested PNs, and private/overlay tags. Shifts dates and maps UIDs."""
    pydicom = pytest.importorskip("pydicom")
    marker = "DCM_MARKER_8812"
    store = TokenStore(private_dir=tmp_path / "priv")
    out_dir = tmp_path / "out"

    src1 = _make_synthetic_dicom(
        tmp_path / f"patient_{marker}_1.dcm",
        sop_uid="1.2.999.100.1.1.1",
        instance_number=1,
        marker=marker,
    )
    src2 = _make_synthetic_dicom(
        tmp_path / f"patient_{marker}_2.dcm",
        sop_uid="1.2.999.100.1.1.2",
        instance_number=2,
        marker=marker,
    )

    assert check_dicom_file(src1) != {}

    out1, counts1, reasons1 = deid_dicom_file(src1, out_dir, store, source_key="s1")
    out2, _, _ = deid_dicom_file(src2, out_dir, store, source_key="s2")
    assert out1 is not None and out2 is not None
    assert reasons1 == []
    assert counts1["private_tag"] >= 2
    assert counts1["curve_or_overlay"] >= 2
    assert counts1["person_name"] >= 1

    # Checks that the output name is IM-<series_token>-<instance_number>.dcm.
    assert out1.name.startswith("IM-") and out1.name.endswith("-0001.dcm")
    assert out2.name.startswith("IM-") and out2.name.endswith("-0002.dcm")
    assert out1.parent == out2.parent
    assert marker not in str(out1)

    ds1 = pydicom.dcmread(str(out1))
    ds2 = pydicom.dcmread(str(out2))

    # Checks the required de-identification markers.
    assert ds1.PatientIdentityRemoved == "YES"
    assert len(ds1.DeidentificationMethodCodeSequence) >= 2

    # Checks that patient tokens stay consistent across slices.
    assert str(ds1.PatientID) == str(ds2.PatientID) == store.tokenize("88776655", "id")
    assert str(ds1.PatientName) == str(ds2.PatientName) == store.tokenize("Jane Sample", "name")

    # Checks that the scrub removes age by default, and also birth date, institution, station, and comments.
    for kw in (
        "PatientBirthDate",
        "PatientBirthTime",
        "PatientAge",
        "PatientSex",
        "PatientAddress",
        "PatientTelephoneNumbers",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "StationName",
        "DeviceSerialNumber",
        "ReferringPhysicianName",
        "PerformingPhysicianName",
        "OperatorsName",
        "AccessionNumber",
        "StudyDescription",
        "SeriesDescription",
        "ImageComments",
        "PatientComments",
    ):
        assert kw not in ds1

    # Dates shifted while keeping exact 15-day interval.
    assert ds1.StudyDate != "20260110"
    assert ds1.SeriesDate != "20260125"
    d_study = datetime.strptime(str(ds1.StudyDate), "%Y%m%d")
    d_series = datetime.strptime(str(ds1.SeriesDate), "%Y%m%d")
    assert (d_series - d_study).days == 15
    assert str(ds1.StudyTime) != "091500"

    # UIDs replaced deterministically and keep intra-study links consistent.
    assert str(ds1.StudyInstanceUID).startswith("2.25.")
    assert ds1.StudyInstanceUID == ds2.StudyInstanceUID
    assert ds1.SeriesInstanceUID == ds2.SeriesInstanceUID
    assert ds1.FrameOfReferenceUID == ds2.FrameOfReferenceUID
    assert ds1.SOPInstanceUID != ds2.SOPInstanceUID
    assert ds1.file_meta.MediaStorageSOPInstanceUID == ds1.SOPInstanceUID

    # Checks that the marker does not appear anywhere in the output bytes.
    assert marker.encode("utf-8") not in out1.read_bytes()
    assert marker.encode("utf-8") not in out2.read_bytes()

    # Checks that the second scan finds zero hits.
    assert check_dicom_file(out1) == {}
    assert check_dicom_file(out2) == {}


def test_dicom_age_bucket_and_pixel_text_review_flags(tmp_path: Path) -> None:
    """Keeps decade age bucket when requested and flags burned-in or SC/US modalities."""
    pydicom = pytest.importorskip("pydicom")
    store = TokenStore(private_dir=tmp_path / "priv")
    out_dir = tmp_path / "out"

    src_burned = _make_synthetic_dicom(
        tmp_path / "burned.dcm",
        burned_in="YES",
        modality="MR",
        sop_uid="1.2.999.200.1",
    )
    src_us = _make_synthetic_dicom(
        tmp_path / "ultra.dcm",
        burned_in="NO",
        modality="US",
        sop_uid="1.2.999.200.2",
        instance_number=2,
    )

    out_burned, _, reasons_burned = deid_dicom_file(
        src_burned,
        out_dir,
        store,
        source_key="b1",
        keep_age_bucket=True,
    )
    out_us, _, reasons_us = deid_dicom_file(
        src_us,
        out_dir,
        store,
        source_key="u1",
        keep_age_bucket=False,
    )
    assert out_burned is not None and out_us is not None
    assert DICOM_REVIEW_PIXEL_TEXT in reasons_burned
    assert DICOM_REVIEW_PIXEL_TEXT in reasons_us

    ds_burned = pydicom.dcmread(str(out_burned))
    assert str(ds_burned.PatientAge) == "050Y"
    assert check_dicom_file(out_burned, keep_age_bucket=True) == {}
    assert check_dicom_file(out_us) == {}


@pytest.mark.parametrize("cut", ["end_of_pixels", "middle_of_file"])
def test_truncated_dicom_fails_closed(tmp_path: Path, cut: str) -> None:
    """Checks that a DICOM cut in PixelData or in the middle gives no output file."""
    pytest.importorskip("pydicom")
    src = _make_synthetic_dicom(tmp_path / "full.dcm")
    raw = src.read_bytes()
    broken = tmp_path / "broken.dcm"
    broken.write_bytes(raw[:-10] if cut == "end_of_pixels" else raw[: len(raw) // 2])

    store = TokenStore(private_dir=tmp_path / "priv")
    out_dir = tmp_path / "out"
    with pytest.raises(DicomIntegrityError):
        deid_dicom_file(broken, out_dir, store, source_key="b")
    assert not out_dir.exists() or not list(out_dir.rglob("*.dcm"))
    with pytest.raises(DicomIntegrityError):
        check_dicom_file(broken)


def _add_unlisted_text(ds: Any) -> None:
    """Adds text tags that a deny list misses."""
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence as DicomSequence

    marker = "ALLOW_MARKER_3141"
    ds.AdmittingDiagnosesDescription = f"Diag {marker}"
    ds.RetrieveAETitle = "AE3141"
    ds.TextValue = f"SR text {marker}"
    content = Dataset()
    content.TextValue = f"Nested SR {marker}"
    ds.ContentSequence = DicomSequence([content])
    ds.PatientWeight = "71.5"
    ds.PatientSize = "1.72"
    ds.add_new((0x0018, 0x9999), "LO", f"no keyword {marker}")
    ds.add_new((0x0018, 0x999B), "UN", f"unknown vr {marker}".encode("ascii"))
    ds.add_new((0x0032, 0x1060), "UN", f"known tag as UN {marker}".encode("ascii"))
    icon = Dataset()
    icon.Rows = 1
    ds.IconImageSequence = DicomSequence([icon])
    # Adds a kept sequence with an unlisted text element inside.
    ref = Dataset()
    ref.ReferencedSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    ref.add_new((0x0008, 0x1150), "UI", "1.2.840.10008.5.1.4.1.1.4")
    ref.add_new((0x0018, 0x1030), "LO", f"protocol {marker}")
    ds.ReferencedImageSequence = DicomSequence([ref])


def test_allow_list_removes_unlisted_text_un_and_keywordless_tags(tmp_path: Path) -> None:
    """Checks that check reports tags outside the allow list and scrub removes them."""
    pydicom = pytest.importorskip("pydicom")
    marker = "ALLOW_MARKER_3141"
    src = _make_synthetic_dicom(tmp_path / "raw.dcm", mutate=_add_unlisted_text)

    raw_hits = check_dicom_file(src)
    assert raw_hits.get("removed_text", 0) >= 1
    assert raw_hits.get("unknown_tag", 0) >= 2
    assert raw_hits.get("removed_tag", 0) >= 3

    store = TokenStore(private_dir=tmp_path / "priv")
    out, counts, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="a")
    assert out is not None
    assert counts["removed_text"] + counts["removed_tag"] >= 4
    ds = pydicom.dcmread(str(out))
    for kw in (
        "AdmittingDiagnosesDescription",
        "RetrieveAETitle",
        "TextValue",
        "ContentSequence",
        "PatientWeight",
        "PatientSize",
        "IconImageSequence",
        "RequestedProcedureDescription",
    ):
        assert kw not in ds
    assert (0x0018, 0x9999) not in ds
    assert (0x0018, 0x999B) not in ds
    assert "ProtocolName" not in ds.ReferencedImageSequence[0]
    assert b"AE3141" not in out.read_bytes()
    assert marker.encode("ascii") not in out.read_bytes()
    assert check_dicom_file(out) == {}


def test_check_reports_leftover_tag_outside_allow_list(tmp_path: Path) -> None:
    """Checks that one leftover unlisted tag in a de-identified file is a hit."""
    pydicom = pytest.importorskip("pydicom")
    src = _make_synthetic_dicom(tmp_path / "raw.dcm")
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="a")
    assert out is not None and check_dicom_file(out) == {}

    ds = pydicom.dcmread(str(out))
    ds.RetrieveAETitle = "LEFTOVER"
    leaked = tmp_path / "leaked.dcm"
    ds.save_as(str(leaked), enforce_file_format=True)
    assert check_dicom_file(leaked).get("removed_text") == 1


def test_media_storage_uid_mapped_without_sop_instance_uid(tmp_path: Path) -> None:
    """Checks that without SOPInstanceUID the file meta UID is still replaced."""
    pydicom = pytest.importorskip("pydicom")
    original_uid = "1.2.999.555.7"

    def _drop_sop(ds: Any) -> None:
        del ds.SOPInstanceUID

    src = _make_synthetic_dicom(tmp_path / "raw.dcm", sop_uid=original_uid, mutate=_drop_sop)
    assert pydicom.dcmread(str(src)).file_meta.MediaStorageSOPInstanceUID == original_uid
    assert check_dicom_file(src).get("uid_not_replaced", 0) >= 1

    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="a")
    assert out is not None
    ds = pydicom.dcmread(str(out))
    assert str(ds.file_meta.MediaStorageSOPInstanceUID).startswith("2.25.")
    assert original_uid.encode("ascii") not in out.read_bytes()
    assert check_dicom_file(out) == {}


def test_time_shift_past_midnight_carries_into_the_date(tmp_path: Path) -> None:
    """Checks that DA + TM and DT move by the full timedelta with day carry.

    The fraction of DT stays, a later series stays later, and an unpaired date
    keeps its day gap to StudyDate.
    """
    pydicom = pytest.importorskip("pydicom")
    store = TokenStore(private_dir=tmp_path / "priv")
    patient_id = "55443322"
    day_shift = store.date_shift_days(patient_id)
    shift = store.time_shift_seconds(patient_id)
    # Sets StudyTime so that it wraps past midnight after the shift. SeriesTime is 10 minutes earlier and does not wrap.
    seconds = 86400 - shift + 120
    study_time = f"{seconds // 3600:02d}{seconds % 3600 // 60:02d}{seconds % 60:02d}"
    series_seconds = seconds - 600
    series_time = (
        f"{series_seconds // 3600:02d}{series_seconds % 3600 // 60:02d}{series_seconds % 60:02d}"
    )

    def _add(ds: Any) -> None:
        ds.SeriesTime = series_time
        ds.AcquisitionDateTime = f"20260110{study_time}.250000"
        ds.ContentDate = "20260125"  # unpaired date: 15 days after StudyDate

    src = _make_synthetic_dicom(
        tmp_path / "raw.dcm",
        patient_id=patient_id,
        study_date="20260110",
        series_date="20260110",
        study_time=study_time,
        mutate=_add,
    )
    out, _, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="a")
    assert out is not None
    ds = pydicom.dcmread(str(out))

    original = datetime.strptime(f"20260110{study_time}", "%Y%m%d%H%M%S")
    expected = original + timedelta(days=day_shift, seconds=shift)
    study = datetime.strptime(f"{ds.StudyDate}{ds.StudyTime}", "%Y%m%d%H%M%S")
    series = datetime.strptime(f"{ds.SeriesDate}{ds.SeriesTime}", "%Y%m%d%H%M%S")
    acquisition = datetime.strptime(str(ds.AcquisitionDateTime), "%Y%m%d%H%M%S.%f")
    assert study == expected
    assert acquisition == expected + timedelta(microseconds=250000)
    assert str(ds.AcquisitionDateTime).endswith(".250000")
    # Checks that the order and the gap of the two series stay the same.
    assert study - series == timedelta(seconds=600)
    content = datetime.strptime(str(ds.ContentDate), "%Y%m%d")
    assert (content - datetime.strptime(str(ds.StudyDate), "%Y%m%d")).days == 15
    assert check_dicom_file(out) == {}


def test_cine_series_keeps_segmentation_geometry(tmp_path: Path) -> None:
    """Checks that de-identified cine slices keep every tag that the segmentation pipeline reads."""
    pydicom = pytest.importorskip("pydicom")
    store = TokenStore(private_dir=tmp_path / "priv")
    out_dir = tmp_path / "out"
    geometry_keywords = (
        "Rows",
        "Columns",
        "PixelSpacing",
        "SliceThickness",
        "SpacingBetweenSlices",
        "ImageOrientationPatient",
        "ImagePositionPatient",
        "SliceLocation",
        "InstanceNumber",
        "TriggerTime",
        "TemporalPositionIdentifier",
        "SamplesPerPixel",
        "PhotometricInterpretation",
        "BitsAllocated",
        "BitsStored",
        "HighBit",
        "PixelRepresentation",
        "RescaleSlope",
        "RescaleIntercept",
        "WindowCenter",
        "WindowWidth",
        "Modality",
        "SOPClassUID",
    )
    sources: list[Path] = []
    for slice_idx in range(2):
        for phase in range(3):
            number = slice_idx * 3 + phase + 1

            def _cine(ds: Any, slice_idx: int = slice_idx, phase: int = phase) -> None:
                ds.PixelSpacing = [1.25, 1.25]
                ds.SliceThickness = "8"
                ds.SpacingBetweenSlices = "10"
                ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                ds.ImagePositionPatient = [-100.0, -90.5, 10.0 * slice_idx]
                ds.SliceLocation = str(10.0 * slice_idx)
                ds.TriggerTime = str(35.5 * phase)
                ds.TemporalPositionIdentifier = phase + 1
                ds.RescaleSlope = "1"
                ds.RescaleIntercept = "0"
                ds.WindowCenter = "300"
                ds.WindowWidth = "600"
                ds.PixelData = (np.arange(16, dtype=np.uint16) + number).tobytes()

            sources.append(
                _make_synthetic_dicom(
                    tmp_path / f"cine_{number}.dcm",
                    sop_uid=f"1.2.999.100.1.1.{number}",
                    instance_number=number,
                    mutate=_cine,
                )
            )

    outputs = []
    for idx, src in enumerate(sources):
        out, _, _ = deid_dicom_file(src, out_dir, store, source_key=f"c{idx}")
        assert out is not None
        outputs.append(out)

    series_uids = set()
    for src, out in zip(sources, outputs):
        before = pydicom.dcmread(str(src))
        after = pydicom.dcmread(str(out))
        for kw in geometry_keywords:
            assert kw in after, kw
            assert after.data_element(kw).value == before.data_element(kw).value, kw
        assert np.array_equal(after.pixel_array, before.pixel_array)
        assert str(after.SeriesInstanceUID).startswith("2.25.")
        series_uids.add(str(after.SeriesInstanceUID))
        assert check_dicom_file(out) == {}
    # Checks that one series stays one series after UID replacement.
    assert len(series_uids) == 1




def _deid_one(tmp_path: Path, **kwargs: Any) -> tuple[Path, Any]:
    """Makes one synthetic DICOM, de-identifies it, and returns (output path, store)."""
    src = _make_synthetic_dicom(tmp_path / "raw.dcm", **kwargs)
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="a")
    assert out is not None
    return out, store


def _resave(ds: Any, path: Path) -> Path:
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_truncated_at_element_boundary_before_pixels_fails(tmp_path: Path) -> None:
    """Checks that an image cut exactly before PixelData is not a valid file without pixels."""
    pydicom = pytest.importorskip("pydicom")
    src = _make_synthetic_dicom(tmp_path / "full.dcm")
    raw_ds = pydicom.dcmread(str(src))
    # Builds an explicit VR OB/OW header: tag (4) + VR (2) + reserved (2) + length (4).
    pixel_start = raw_ds._dict[pydicom.tag.Tag(0x7FE0, 0x0010)].value_tell - 12
    cut = tmp_path / "cut.dcm"
    cut.write_bytes(src.read_bytes()[:pixel_start])

    store = TokenStore(private_dir=tmp_path / "priv")
    with pytest.raises(DicomIntegrityError):
        deid_dicom_file(cut, tmp_path / "out", store, source_key="c")
    with pytest.raises(DicomIntegrityError):
        check_dicom_file(cut)


def test_valid_file_ending_with_a_sequence_is_not_rejected(tmp_path: Path) -> None:
    """Checks that a sequence as last element is no truncation (no false failure)."""
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence as DicomSequence

    def _trailing_sequence(ds: Any) -> None:
        item = Dataset()
        item.add_new((0x0400, 0x0005), "US", 1)  # MACIDNumber
        ds.DigitalSignaturesSequence = DicomSequence([item])

    out, _ = _deid_one(tmp_path, mutate=_trailing_sequence)
    assert check_dicom_file(out) == {}


def test_code_meaning_and_code_value_are_scanned(tmp_path: Path) -> None:
    """Checks that CodeMeaning text is scanned; a standard SNOMED code value is no hit."""
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence as DicomSequence

    def _codes(ds: Any) -> None:
        region = Dataset()
        region.CodeValue = "80891009"
        region.CodingSchemeDesignator = "SCT"
        region.CodeMeaning = "Heart"
        ds.AnatomicRegionSequence = DicomSequence([region])
        derivation = Dataset()
        derivation.CodeValue = "88776655"
        derivation.CodingSchemeDesignator = "99LOCAL"
        derivation.CodeMeaning = "Call 0912-345-678"
        ds.DerivationCodeSequence = DicomSequence([derivation])

    out, _ = _deid_one(tmp_path, mutate=_codes)
    hits = check_dicom_file(out)
    assert hits.get("phone") == 1
    assert hits.get("mrn") == 1  # the local code value, not the SNOMED code


def test_preamble_is_cleared_and_checked(tmp_path: Path) -> None:
    """Checks that patient text in the 128-byte preamble does not reach the output."""
    pydicom = pytest.importorskip("pydicom")
    marker = b"PREAMBLE_MARKER_77"

    def _preamble(ds: Any) -> None:
        ds.preamble = marker + b"\x00" * (128 - len(marker))

    raw = _make_synthetic_dicom(tmp_path / "pre.dcm", mutate=_preamble)
    assert marker in raw.read_bytes()
    assert check_dicom_file(raw).get("dicom_preamble") == 1

    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(raw, tmp_path / "out", store, source_key="p")
    assert out is not None
    assert marker not in out.read_bytes()
    assert pydicom.dcmread(str(out)).preamble == b"\x00" * 128
    assert check_dicom_file(out) == {}


def test_explicit_vr_spoof_is_removed(tmp_path: Path) -> None:
    """Checks that a text tag written with VR CS or DS does not pass as a code or number."""
    pydicom = pytest.importorskip("pydicom")

    def _spoof(ds: Any) -> None:
        ds.add_new((0x0040, 0xA160), "CS", "JANEDOE")  # TextValue (UT)
        ds.add_new((0x0018, 0x9423), "CS", "SECRETPROTO")  # AcquisitionProtocolName (LO)
        ds.add_new((0x0008, 0x0054), "DS", "12.5")  # RetrieveAETitle (AE)

    raw = _make_synthetic_dicom(tmp_path / "spoof.dcm", mutate=_spoof)
    assert check_dicom_file(raw).get("vr_mismatch", 0) >= 2
    store = TokenStore(private_dir=tmp_path / "priv")
    out, counts, _ = deid_dicom_file(raw, tmp_path / "out", store, source_key="s")
    assert out is not None
    assert counts["vr_mismatch"] >= 2
    ds = pydicom.dcmread(str(out))
    for tag in ((0x0040, 0xA160), (0x0018, 0x9423), (0x0008, 0x0054)):
        assert tag not in ds
    assert b"JANEDOE" not in out.read_bytes()
    assert b"SECRETPROTO" not in out.read_bytes()


def test_patient_measures_and_non_image_groups_are_removed(tmp_path: Path) -> None:
    """Checks that the scrub removes PS3.15 demographic numbers and non-image group tags."""
    pydicom = pytest.importorskip("pydicom")

    def _measures(ds: Any) -> None:
        ds.PatientBodyMassIndex = "24.2"
        ds.MeasuredAPDimension = "21.5"
        ds.MeasuredLateralDimension = "30.1"
        ds.add_new((0x0004, 0x1130), "CS", "FILESETX")  # FileSetID
        ds.add_new((0x0040, 0x0253), "SH", "PPS1")  # PerformedProcedureStepID
        ds.add_new((0x0038, 0x0300), "LO", "Ward 7")  # CurrentPatientLocation

    out, _ = _deid_one(tmp_path, mutate=_measures)
    ds = pydicom.dcmread(str(out))
    for kw in ("PatientBodyMassIndex", "MeasuredAPDimension", "MeasuredLateralDimension"):
        assert kw not in ds
    assert (0x0004, 0x1130) not in ds
    assert (0x0040, 0x0253) not in ds
    assert check_dicom_file(out) == {}


def test_kept_number_strings_are_scanned(tmp_path: Path) -> None:
    """Checks that an IS or DS value that looks like an identifier is a hit."""
    pydicom = pytest.importorskip("pydicom")
    out, _ = _deid_one(tmp_path)
    ds = pydicom.dcmread(str(out))
    ds.AcquisitionNumber = "88776655"
    leaked = _resave(ds, tmp_path / "leaked.dcm")
    assert check_dicom_file(leaked).get("mrn") == 1


def test_check_reports_bad_dates_empty_sequences_uids_and_file_meta(tmp_path: Path) -> None:
    """Checks that check finds free text in DA, empty removed sequences, raw UIDs, and meta text."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.sequence import Sequence as DicomSequence

    out, _ = _deid_one(tmp_path)
    assert check_dicom_file(out) == {}
    cases = {
        "bad_temporal_value": lambda d: setattr(d, "StudyDate", "Wang 2026"),
        "removed_sequence": lambda d: setattr(d, "ReferencedPatientSequence", DicomSequence([])),
        "uid_not_replaced": lambda d: setattr(d, "FrameOfReferenceUID", "1.2.840.10008.99.1"),
        "file_meta_text": lambda d: setattr(d.file_meta, "ImplementationVersionName", "JANE_PC"),
    }
    for key, change in cases.items():
        ds = pydicom.dcmread(str(out))
        change(ds)
        leaked = _resave(ds, tmp_path / f"{key}.dcm")
        if key == "file_meta_text":
            # Notes that save_as keeps the changed meta value only without enforce_file_format.
            ds.save_as(str(leaked))
        assert check_dicom_file(leaked).get(key, 0) >= 1, key


def test_standard_prefix_instance_uid_is_mapped(tmp_path: Path) -> None:
    """Checks that scrub and check agree for an instance UID under 1.2.840.10008."""
    pydicom = pytest.importorskip("pydicom")
    out, _ = _deid_one(tmp_path, sop_uid="1.2.840.10008.99.12345")
    ds = pydicom.dcmread(str(out))
    assert str(ds.SOPInstanceUID).startswith("2.25.")
    assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
    assert check_dicom_file(out) == {}


def test_file_meta_implementation_values_are_fixed(tmp_path: Path) -> None:
    """Checks that the source ImplementationVersionName and class UID do not stay."""
    pydicom = pytest.importorskip("pydicom")

    def _meta(ds: Any) -> None:
        ds.file_meta.ImplementationVersionName = "HOSP_PC_42"

    src = _make_synthetic_dicom(tmp_path / "meta.dcm", mutate=_meta)
    # Writes the raw value back, because pydicom sets its own name with enforce_file_format.
    ds = pydicom.dcmread(str(src))
    ds.file_meta.ImplementationVersionName = "HOSP_PC_42"
    ds.save_as(str(src))
    assert check_dicom_file(src).get("file_meta_text") == 1
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(src, tmp_path / "out", store, source_key="m")
    assert out is not None
    assert b"HOSP_PC_42" not in out.read_bytes()
    assert check_dicom_file(out) == {}




def test_kept_and_mapped_uids_follow_the_uid_rules(tmp_path: Path) -> None:
    """Checks that private class OIDs and ContextGroupExtensionCreatorUID are mapped."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence as DicomSequence

    private_class = "1.3.6.1.4.1.99999.7.1"
    creator = "1.3.6.1.4.1.99999.8.2"

    def _uids(ds: Any) -> None:
        region = Dataset()
        region.CodeValue = "80891009"
        region.CodingSchemeDesignator = "SCT"
        region.CodeMeaning = "Heart"
        region.ContextGroupExtensionCreatorUID = creator
        region.CodingSchemeUID = "2.16.840.1.113883.6.96"
        ds.AnatomicRegionSequence = DicomSequence([region])
        ref = Dataset()
        ref.ReferencedSOPClassUID = private_class
        ref.ReferencedSOPInstanceUID = "1.2.999.100.1.1.9"
        ds.ReferencedImageSequence = DicomSequence([ref])

    raw = _make_synthetic_dicom(tmp_path / "raw.dcm", mutate=_uids)
    assert check_dicom_file(raw).get("uid_not_replaced", 0) >= 2
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(raw, tmp_path / "out", store, source_key="u")
    assert out is not None
    ds = pydicom.dcmread(str(out))
    region = ds.AnatomicRegionSequence[0]
    assert str(region.ContextGroupExtensionCreatorUID).startswith("2.25.")
    assert str(region.CodingSchemeUID) == "2.16.840.1.113883.6.96"
    assert str(ds.ReferencedImageSequence[0].ReferencedSOPClassUID).startswith("2.25.")
    for uid in (private_class.encode(), creator.encode(), b"1.2.826.0.1.3680043.8.498.1"):
        assert uid not in out.read_bytes()
    assert check_dicom_file(out) == {}


def test_check_validates_uid_syntax_and_implementation_class_uid(tmp_path: Path) -> None:
    """Checks that check finds text in UI values and a source ImplementationClassUID."""
    pydicom = pytest.importorskip("pydicom")
    out, _ = _deid_one(tmp_path)
    assert check_dicom_file(out) == {}

    ds = pydicom.dcmread(str(out))
    ds.FrameOfReferenceUID = "2.25.JaneDoe88776655"
    ds.SOPClassUID = "1.2.840.10008.JANE"
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.JANE"
    leaked = tmp_path / "bad_uid.dcm"
    ds.save_as(str(leaked))
    assert check_dicom_file(leaked).get("uid_not_replaced", 0) >= 3

    ds = pydicom.dcmread(str(out))
    ds.file_meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"
    meta = tmp_path / "meta.dcm"
    ds.save_as(str(meta))
    assert check_dicom_file(meta).get("uid_not_replaced") == 1


def test_write_validation_stays_on_when_global_setting_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that write validation is WARN even if a caller set IGNORE."""
    pydicom = pytest.importorskip("pydicom")
    import cmr.deid.dicom as dicom_mod

    raw = _make_synthetic_dicom(tmp_path / "raw.dcm")
    monkeypatch.setattr(pydicom.config.settings, "writing_validation_mode", pydicom.config.IGNORE)
    seen: list[int] = []
    real_save = dicom_mod._save_dicom

    def _spy_save(ds: Any, path: Path) -> None:
        seen.append(pydicom.config.settings.writing_validation_mode)
        real_save(ds, path)

    monkeypatch.setattr(dicom_mod, "_save_dicom", _spy_save)
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(raw, tmp_path / "out", store, source_key="w")
    assert out is not None
    assert seen == [pydicom.config.WARN]
    # Checks that the caller setting comes back after the write.
    assert pydicom.config.settings.writing_validation_mode == pydicom.config.IGNORE




def test_uids_under_2_25_are_also_remapped(tmp_path: Path) -> None:
    """Checks that an original UID under 2.25 is mapped, not kept as it is."""
    pydicom = pytest.importorskip("pydicom")
    study = "2.25.111122223333444455556666777788889999"
    sop = "2.25.999988887777666655554444333322221111"
    out, _ = _deid_one(tmp_path, study_uid=study, sop_uid=sop)
    ds = pydicom.dcmread(str(out))
    assert str(ds.StudyInstanceUID) != study
    assert str(ds.SOPInstanceUID) != sop
    assert str(ds.StudyInstanceUID).startswith("2.25.")
    assert study.encode() not in out.read_bytes()
    assert sop.encode() not in out.read_bytes()


def _jpeg_frame(comment: bytes | None) -> bytes:
    """Builds a minimal JPEG header: SOI, optional COM, SOS, one data byte, EOI."""
    frame = b"\xff\xd8"
    if comment is not None:
        frame += b"\xff\xfe" + (len(comment) + 2).to_bytes(2, "big") + comment
    frame += b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00" + b"\x00" + b"\xff\xd9"
    return frame


def _jpeg_mutator(comment: bytes | None) -> Callable[[Any], None]:
    def _mutate(ds: Any) -> None:
        from pydicom.encaps import encapsulate
        from pydicom.uid import JPEGBaseline8Bit

        ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.NumberOfFrames = 1
        ds.PixelData = encapsulate([_jpeg_frame(comment)])
        ds["PixelData"].VR = "OB"
        ds["PixelData"].is_undefined_length = True

    return _mutate


def test_jpeg_comment_in_pixel_data_fails_closed(tmp_path: Path) -> None:
    """Checks that a JPEG COM segment with a name in the pixel data writes nothing."""
    pytest.importorskip("pydicom")
    text = b"WANG^XIAOMING A123456789"
    raw = _make_synthetic_dicom(tmp_path / "jpeg.dcm", mutate=_jpeg_mutator(text))
    assert text in raw.read_bytes()
    assert check_dicom_file(raw).get("pixel_data_text_segment") == 1

    store = TokenStore(private_dir=tmp_path / "priv")
    with pytest.raises(DicomIntegrityError) as info:
        deid_dicom_file(raw, tmp_path / "out", store, source_key="j")
    assert info.value.args[0] == "pixel_data_text_segment"
    assert not list((tmp_path / "out").rglob("*.dcm"))


def test_jpeg_without_text_segments_passes(tmp_path: Path) -> None:
    """Checks that a JPEG frame without COM or APPn segments is not a hit."""
    pytest.importorskip("pydicom")
    raw = _make_synthetic_dicom(tmp_path / "jpeg.dcm", mutate=_jpeg_mutator(None))
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, _ = deid_dicom_file(raw, tmp_path / "out", store, source_key="j")
    assert out is not None
    assert check_dicom_file(out) == {}


@pytest.mark.parametrize(
    ("signed", "values", "flagged"),
    [
        (False, [100, 4095, 0, 7], False),
        (False, [100, 0x2000 | 5, 0, 7], True),
        (True, [5, 0xF800, 0xFFFF, 0x07FF], False),  # sign extension of 12-bit values
        (True, [5, 0x4800, 0, 0], True),
    ],
)
def test_pixel_bits_above_bits_stored_go_to_review(
    tmp_path: Path, signed: bool, values: list[int], flagged: bool
) -> None:
    """Checks that bits outside BitsStored (old overlay text) need review."""
    pytest.importorskip("pydicom")
    from cmr.deid.rules import DICOM_REVIEW_PIXEL_BITS

    def _bits(ds: Any) -> None:
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 1 if signed else 0
        pixels = np.array(values * 4, dtype=np.uint16)
        ds.PixelData = pixels.tobytes()

    raw = _make_synthetic_dicom(tmp_path / "bits.dcm", mutate=_bits)
    store = TokenStore(private_dir=tmp_path / "priv")
    out, _, reasons = deid_dicom_file(raw, tmp_path / "out", store, source_key="b")
    assert out is not None
    assert (DICOM_REVIEW_PIXEL_BITS in reasons) is flagged
    assert ("pixel_bits_outside_stored" in check_dicom_file(out)) is flagged


def test_jpeg_comment_after_sos_is_found(tmp_path: Path) -> None:
    """Checks that a COM segment between scans (progressive JPEG) is found."""
    pytest.importorskip("pydicom")
    import cmr.deid.dicom as dicom_mod

    text = b"WANG^XIAOMING A123456789"
    sos = b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00"
    frame = (
        b"\xff\xd8" + sos + b"\x12\xff\x00\x34\xff\xd0\x56"
        + b"\xff\xfe" + (len(text) + 2).to_bytes(2, "big") + text
        + sos + b"\x00" + b"\xff\xd9"
    )
    assert dicom_mod._jpeg_text_segments(frame) == 1
    clean = b"\xff\xd8" + sos + b"\x12\xff\x00\x34" + sos + b"\x00\xff\xd9"
    assert dicom_mod._jpeg_text_segments(clean) == 0


def test_cs_and_tool_values_do_not_match_batch_names(tmp_path: Path) -> None:
    """Checks that a batch name "Primary" does not hit ImageType or YES."""
    pytest.importorskip("pydicom")

    def _image_type(ds: Any) -> None:
        ds.ImageType = ["ORIGINAL", "PRIMARY", "CINE"]

    out, _ = _deid_one(tmp_path, mutate=_image_type)
    assert check_dicom_file(out, name_dict=["Primary", "Yes", "Basic", "Original"]) == {}
