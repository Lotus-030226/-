"""Applies the DICOM Basic Application Level Confidentiality Profile to DICOM files."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
import logging
import os
from pathlib import Path
import re
import secrets
from typing import Any, Iterator, Sequence
import warnings

from cmr.deid.rules import (
    DICOM_AGE_BUCKET_RE,
    DICOM_BINARY_VRS,
    DICOM_FILE_META_KEEP_KEYWORDS,
    DICOM_IMAGE_SOP_COMPONENTS,
    DICOM_KEEP_BINARY_KEYWORDS,
    DICOM_KEEP_SEQUENCE_KEYWORDS,
    DICOM_KEEP_TEXT_KEYWORDS,
    DICOM_NON_IMAGE_GROUP_KEEP_KEYWORDS,
    DICOM_NON_IMAGE_GROUPS,
    DICOM_PIXEL_TEXT_MODALITIES,
    DICOM_REMOVE_KEYWORDS,
    DICOM_REVIEW_PIXEL_BITS,
    DICOM_REVIEW_PIXEL_TEXT,
    DICOM_SECONDARY_CAPTURE_UID_PREFIX,
    DICOM_STANDARD_CODE_SHAPES,
    DICOM_STORAGE_SOP_PREFIX,
    DICOM_TEXT_VRS,
    DICOM_CODING_SCHEME_UID_ROOTS,
    DICOM_KEPT_UID_ROOTS,
    DICOM_UID_KEEP_KEYWORDS,
    DICOM_UID_SYNTAX_RE,
    DICOM_VALID_SEX_VALUES,
    DICOM_VR_COMPAT_GROUPS,
    is_token,
)
from cmr.deid.text import check_string, compile_dict_pattern
from cmr.deid.tokens import UID_ROOT, TokenStore

_DICOM_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_DICOM_TIME_RE = re.compile(r"^(\d{2})(\d{2})?(\d{2})?(?:\.(\d{1,6}))?$")
_DICOM_DT_RE = re.compile(
    r"^(\d{4})(\d{2})(\d{2})(?:(\d{2})(?:(\d{2})(?:(\d{2})(?:\.(\d{1,6}))?)?)?)?([+-]\d{4})?$"
)
_DICOM_AGE_RE = re.compile(r"^(\d{1,3})([DWMY])$", re.IGNORECASE)
_PIXEL_KEYWORDS = ("PixelData", "FloatPixelData", "DoubleFloatPixelData")
_IMAGE_DESCRIPTION_KEYWORDS = ("Rows", "Columns", "BitsAllocated", "PhotometricInterpretation")
_DEID_VERSION_NAME = "CMR_DEID"
# Holds the fixed implementation class UID for files that this tool writes (2.25 form).
_DEID_IMPLEMENTATION_UID = "2.25.207186350153426116393853339766386412881"


def _require_pydicom() -> Any:
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError(
            "pydicom is required for DICOM de-identification. Install with: uv sync --extra deid"
        ) from exc
    return pydicom


class DicomIntegrityError(ValueError):
    """Signals a damaged DICOM file or a pydicom problem."""


@contextmanager
def _strict_pydicom(*, relax_reading: bool) -> Iterator[None]:
    """Records pydicom warnings and log lines, shows none, and fails on any of them.

    With relax_reading, value validation on read is off: raw files often have long
    values in tags that the scrub removes. Write validation always stays on.
    Log lines and warnings can hold original values, so they are never shown.
    """
    pydicom = _require_pydicom()
    config = pydicom.config
    old_read_mode = config.settings.reading_validation_mode
    old_write_mode = config.settings.writing_validation_mode
    logger = logging.getLogger("pydicom")
    old_propagate = logger.propagate
    old_level = logger.level
    old_handlers = list(logger.handlers)
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger.handlers = [_Collect(level=logging.WARNING)]
    logger.propagate = False
    logger.setLevel(logging.WARNING)
    if relax_reading:
        config.settings.reading_validation_mode = config.IGNORE
    # Sets write validation explicitly: other code in this process can change it.
    config.settings.writing_validation_mode = config.WARN
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield
        if caught or records:
            raise DicomIntegrityError("pydicom_warning")
    finally:
        config.settings.reading_validation_mode = old_read_mode
        config.settings.writing_validation_mode = old_write_mode
        logger.handlers = old_handlers
        logger.propagate = old_propagate
        logger.setLevel(old_level)


def _read_dicom_strict(path: Path) -> Any:
    """Reads a DICOM file and fails closed when the file is truncated or damaged."""
    pydicom = _require_pydicom()
    size = path.stat().st_size
    with path.open("rb") as handle:
        ds = pydicom.dcmread(handle, force=False)
        end = handle.tell()
    if len(ds) == 0:
        raise DicomIntegrityError("empty_dataset")
    if end != size:
        raise DicomIntegrityError("unread_bytes")
    _verify_raw_lengths(ds, size)
    # Converts every raw element now, so that parse problems occur inside the strict context.
    for _ in ds.iterall():
        pass
    _verify_pixel_data(ds)
    return ds


def _verify_raw_lengths(ds: Any, size: int) -> None:
    """Makes sure that no element with a defined length ends after the end of the file."""
    from pydicom.dataelem import RawDataElement

    for elem in list(ds._dict.values()):
        if isinstance(elem, RawDataElement):
            if elem.length != 0xFFFFFFFF and elem.value_tell + elem.length > size:
                raise DicomIntegrityError("truncated_file")
        elif getattr(elem, "VR", None) == "SQ" and elem.value is not None:
            for item in elem.value:
                _verify_raw_lengths(item, size)


def _is_image(ds: Any) -> bool:
    """Returns True when the dataset describes an image (so it must hold pixel data)."""
    if any(kw in ds for kw in _IMAGE_DESCRIPTION_KEYWORDS):
        return True
    sop_class = str(ds.get("SOPClassUID", "") or "").strip()
    if sop_class.startswith(DICOM_STORAGE_SOP_PREFIX):
        component = sop_class[len(DICOM_STORAGE_SOP_PREFIX):].split(".", 1)[0]
        return component in DICOM_IMAGE_SOP_COMPONENTS
    return False


def _verify_pixel_data(ds: Any) -> None:
    """Makes sure that an image has pixel data with the length of its description."""
    present = [kw for kw in _PIXEL_KEYWORDS if kw in ds]
    if not present:
        if _is_image(ds):
            raise DicomIntegrityError("missing_pixel_data")
        return
    if len(present) > 1:
        raise DicomIntegrityError("multiple_pixel_data")
    data = ds[present[0]].value
    if not data:
        raise DicomIntegrityError("empty_pixel_data")
    file_meta = getattr(ds, "file_meta", None)
    syntax = getattr(file_meta, "TransferSyntaxUID", None) if file_meta is not None else None
    if present[0] == "PixelData" and syntax is not None and getattr(syntax, "is_compressed", False):
        from pydicom.encaps import generate_fragments

        try:
            fragments = list(generate_fragments(data))
        except Exception as exc:
            raise DicomIntegrityError("bad_encapsulated_pixel_data") from exc
        if not fragments:
            raise DicomIntegrityError("bad_encapsulated_pixel_data")
        return
    try:
        rows = int(ds.Rows)
        cols = int(ds.Columns)
        samples = int(ds.get("SamplesPerPixel", 1) or 1)
        bits = int(ds.BitsAllocated)
        frames = int(str(ds.get("NumberOfFrames", 1) or 1).strip())
    except (AttributeError, TypeError, ValueError) as exc:
        raise DicomIntegrityError("missing_pixel_description") from exc
    expected = (rows * cols * samples * bits * frames + 7) // 8
    actual = len(data)
    # Adds one pad byte to odd lengths.
    if actual < expected or actual > expected + 1:
        raise DicomIntegrityError("pixel_data_length_mismatch")


_JPEG_FAMILY_SYNTAX_PREFIX = "1.2.840.10008.1.2.4."


def _jpeg_text_segments(frame: bytes) -> int:
    """Counts JPEG or JPEG-LS header segments that can hold text (COM, APPn).

    Allowed: a plain JFIF APP0 without a thumbnail and an Adobe APP14.
    A header that does not parse counts as one hit (fail closed).
    """
    hits = 0
    pos = 2
    while pos + 2 <= len(frame):
        if frame[pos] != 0xFF:
            return hits + 1
        marker = frame[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        pos += 2
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xD9:
            return hits
        length = int.from_bytes(frame[pos:pos + 2], "big")
        if length < 2 or pos + length > len(frame):
            return hits + 1
        if marker == 0xDA:
            # Skips the entropy-coded data after SOS. A progressive JPEG has more
            # segments (also COM) between scans, so keep reading until EOI.
            pos += length
            while pos + 1 < len(frame):
                if frame[pos] == 0xFF and frame[pos + 1] not in (0x00, 0xFF) and not (
                    0xD0 <= frame[pos + 1] <= 0xD7
                ):
                    break
                pos += 1
            continue
        segment = frame[pos + 2:pos + length]
        if marker == 0xFE:
            hits += 1
        elif 0xE0 <= marker <= 0xEF:
            plain_jfif = marker == 0xE0 and segment.startswith(b"JFIF\x00") and length == 16
            adobe = marker == 0xEE and segment.startswith(b"Adobe") and length == 14
            if not (plain_jfif or adobe):
                hits += 1
        pos += length
    return hits + 1


def _j2k_text_segments(frame: bytes) -> int:
    """Counts JPEG 2000 main header COM segments. A bad header counts as one hit."""
    hits = 0
    pos = 2
    while pos + 4 <= len(frame):
        marker = int.from_bytes(frame[pos:pos + 2], "big")
        if marker in (0xFF90, 0xFF93, 0xFFD9):
            return hits
        if marker >> 8 != 0xFF:
            return hits + 1
        length = int.from_bytes(frame[pos + 2:pos + 4], "big")
        if length < 2 or pos + 2 + length > len(frame):
            return hits + 1
        if marker == 0xFF64:
            hits += 1
        pos += 2 + length
    return hits + 1


def _pixel_text_segments(ds: Any) -> int:
    """Counts text-capable segments in JPEG-family encapsulated pixel data frames."""
    file_meta = getattr(ds, "file_meta", None)
    syntax = str(getattr(file_meta, "TransferSyntaxUID", "") or "") if file_meta is not None else ""
    if "PixelData" not in ds or not syntax.startswith(_JPEG_FAMILY_SYNTAX_PREFIX):
        return 0
    from pydicom.encaps import generate_frames

    try:
        frames_n = int(str(ds.get("NumberOfFrames", 1) or 1).strip())
        frames = list(generate_frames(ds.PixelData, number_of_frames=frames_n))
    except Exception:
        return 1
    hits = 0
    for frame in frames:
        frame = bytes(frame)
        if frame[:2] == b"\xff\xd8":
            hits += _jpeg_text_segments(frame)
        elif frame[:2] == b"\xff\x4f":
            hits += _j2k_text_segments(frame)
        else:
            # For example a JP2 file with boxes: boxes can hold XML text.
            hits += 1
    return hits


def _pixel_bits_outside_stored(ds: Any) -> bool:
    """Returns True when native pixel data has bits set outside BitsStored.

    Old devices put overlay text in these bits. Signed data may carry the sign there.
    """
    import numpy as np

    file_meta = getattr(ds, "file_meta", None)
    syntax = getattr(file_meta, "TransferSyntaxUID", None) if file_meta is not None else None
    if "PixelData" not in ds or (syntax is not None and getattr(syntax, "is_compressed", False)):
        return False
    try:
        allocated = int(ds.BitsAllocated)
        stored = int(ds.BitsStored)
        high = int(ds.get("HighBit", stored - 1))
        signed = int(ds.get("PixelRepresentation", 0) or 0) == 1
    except (AttributeError, TypeError, ValueError):
        return False
    if allocated not in (8, 16, 32) or stored >= allocated:
        return False
    order = ">" if str(syntax) == "1.2.840.10008.1.2.2" else "<"
    dtype = np.dtype(f"{order}u{allocated // 8}")
    data = bytes(ds.PixelData)
    usable = len(data) - len(data) % dtype.itemsize
    values = np.frombuffer(data[:usable], dtype=dtype).astype(np.uint64)
    low = high - stored + 1
    if low > 0 and np.any(values & np.uint64((1 << low) - 1)):
        return True
    above = values >> np.uint64(high + 1)
    if not signed:
        return bool(np.any(above))
    sign = (values >> np.uint64(high)) & np.uint64(1)
    full = np.uint64((1 << (allocated - high - 1)) - 1)
    return bool(np.any(above != sign * full))


def _mapped_uid_ok(value: str) -> bool:
    """Returns True for a UID under the local 2.25 root with digits and dots only."""
    return bool(DICOM_UID_SYNTAX_RE.fullmatch(value)) and value.startswith(UID_ROOT)


def _kept_uid_ok(keyword: str, value: str) -> bool:
    """Returns True for a kept UID (class, syntax, scheme) with a standard root."""
    roots = DICOM_CODING_SCHEME_UID_ROOTS if keyword == "CodingSchemeUID" else DICOM_KEPT_UID_ROOTS
    return bool(DICOM_UID_SYNTAX_RE.fullmatch(value)) and value.startswith(roots)


def _uid_values(elem: Any) -> list[str]:
    if elem.value is None:
        return []
    values = list(elem.value) if elem.VM > 1 else [elem.value]
    return [str(v or "").strip() for v in values]


def _add_count(counts: dict[str, int], key: str, amount: int = 1) -> None:
    if amount > 0:
        counts[key] = counts.get(key, 0) + amount


# Shifts dates and times (DICOM 113107, Retain Longitudinal Temporal Information Modified Dates).
# - A DA + TM pair (XxxDate + XxxTime) and a DT with a time move by the full
#   timedelta(days=day_shift, seconds=time_shift). The date gets the day carry.
# - A DA without a TM moves by day_shift plus the "anchor" carry of the
#   StudyDate + StudyTime pair. Thus StudyDate and an unpaired SeriesDate keep
#   their day gap.
# - A TM without a DA moves by time_shift modulo 24 hours.
# - Fractional seconds stay. The shift removes a DT time zone offset.


def _parse_da(text: str) -> datetime | None:
    match = _DICOM_DATE_RE.fullmatch(text.strip())
    if not match:
        return None
    try:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _parse_tm(text: str) -> tuple[int, str] | None:
    """Returns (seconds of day, fraction digits) for a TM value, or None."""
    match = _DICOM_TIME_RE.fullmatch(text.strip())
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2) or "0")
    second = int(match.group(3) or "0")
    if hour > 23 or minute > 59 or second > 59:
        return None
    return hour * 3600 + minute * 60 + second, match.group(4) or ""


def _format_time(moment: datetime, frac: str) -> str:
    base = moment.strftime("%H%M%S")
    return f"{base}.{frac}" if frac else base


def _shift_da(raw: str, days: int) -> str:
    """Shifts a DICOM DA value (YYYYMMDD) by a number of days."""
    day = _parse_da(raw)
    if day is None:
        return ""
    return (day + timedelta(days=days)).strftime("%Y%m%d")


def _shift_tm(raw: str, time_shift: int) -> str:
    """Shifts a TM value without a date by time_shift seconds modulo 24 hours."""
    parsed = _parse_tm(raw)
    if parsed is None:
        return ""
    seconds, frac = parsed
    moment = datetime(2000, 1, 1) + timedelta(seconds=(seconds + time_shift) % 86400)
    return _format_time(moment, frac)


def _shift_pair(da_raw: str, tm_raw: str, day_shift: int, time_shift: int) -> tuple[str, str] | None:
    """Shifts a DA + TM pair by the full timedelta, with the day carry."""
    day = _parse_da(da_raw)
    parsed = _parse_tm(tm_raw)
    if day is None or parsed is None:
        return None
    seconds, frac = parsed
    moment = day + timedelta(seconds=seconds) + timedelta(days=day_shift, seconds=time_shift)
    return moment.strftime("%Y%m%d"), _format_time(moment, frac)


def _shift_dt(raw: str, day_shift: int, time_shift: int, anchor_carry: int) -> str:
    """Shifts a DT value. With a time, the shift is the full timedelta. Without a time, it works like an unpaired DA."""
    match = _DICOM_DT_RE.fullmatch(raw.strip())
    if not match:
        return ""
    try:
        day = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return ""
    if match.group(4) is None:
        return (day + timedelta(days=day_shift + anchor_carry)).strftime("%Y%m%d")
    hour = int(match.group(4))
    minute = int(match.group(5) or "0")
    second = int(match.group(6) or "0")
    if hour > 23 or minute > 59 or second > 59:
        return ""
    moment = day + timedelta(hours=hour, minutes=minute, seconds=second)
    moment += timedelta(days=day_shift, seconds=time_shift)
    frac = match.group(7) or ""
    return moment.strftime("%Y%m%d") + _format_time(moment, frac)


def _date_time_pairs(ds: Any) -> dict[str, str]:
    """Maps each TM keyword that has a matching DA keyword to that DA keyword."""
    pairs: dict[str, str] = {}
    for elem in ds:
        kw = elem.keyword
        if elem.VR != "TM" or not kw or not kw.endswith("Time") or elem.VM != 1:
            continue
        date_kw = kw[: -len("Time")] + "Date"
        if date_kw in ds and ds[date_kw].VR == "DA" and ds[date_kw].VM == 1:
            pairs[kw] = date_kw
    return pairs


def _anchor_carry(ds: Any, time_shift: int) -> int:
    """Returns the day carry of the StudyDate + StudyTime pair (0 without the pair)."""
    if "StudyDate" not in ds or "StudyTime" not in ds:
        return 0
    if _parse_da(str(ds.StudyDate or "")) is None:
        return 0
    parsed = _parse_tm(str(ds.StudyTime or ""))
    if parsed is None:
        return 0
    return (parsed[0] + time_shift) // 86400


def _bucket_age(raw: str) -> str | None:
    """Converts a DICOM AS age value to a decade bucket (e.g. 054Y -> 050Y)."""
    match = _DICOM_AGE_RE.fullmatch(raw.strip())
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2).upper()
    if unit == "Y":
        years = amount
    elif unit == "M":
        years = amount // 12
    elif unit == "W":
        years = amount // 52
    else:
        years = amount // 365
    bucket = min((years // 10) * 10, 90)
    return f"{bucket:03d}Y"


def _apply_multi(value: Any, fn: Any) -> Any:
    """Applies fn to a scalar value or each item of a DICOM MultiValue."""
    from pydicom.multival import MultiValue

    if isinstance(value, MultiValue):
        return [fn(str(item)) for item in value]
    return fn(str(value))


def _needs_pixel_text_review(ds: Any) -> bool:
    """Returns True if BurnedInAnnotation is YES or modality is SC/US."""
    burned = str(ds.get("BurnedInAnnotation", "")).strip().upper()
    if burned == "YES":
        return True
    modality = str(ds.get("Modality", "")).strip().upper()
    if modality in DICOM_PIXEL_TEXT_MODALITIES:
        return True
    sop_class = str(ds.get("SOPClassUID", "")).strip()
    if sop_class.startswith(DICOM_SECONDARY_CAPTURE_UID_PREFIX):
        return True
    return False


# Defines element actions. _classify gives one action. Scrub and check both use it.
# Actions that start with "remove:" delete the element; the rest names the kind.
_ACTION_KEEP = "keep"
# Elements that this tool writes with fixed text. The second scan does not match
# batch names against them (a CSV cell "yes" must not hit PatientIdentityRemoved).
_TOOL_WRITTEN_KEYWORDS = frozenset({
    "PatientIdentityRemoved",
    "DeidentificationMethod",
    "DeidentificationMethodCodeSequence",
})
_ALWAYS_SCANNED_ACTIONS = ("text", "code", "number_string")


def _is_overlay_or_curve(tag: Any) -> bool:
    return 0x5000 <= tag.group <= 0x50FF or 0x6000 <= tag.group <= 0x60FF


def _vr_parts(vr: str) -> set[str]:
    """Splits an ambiguous VR such as "OB or OW" into its parts."""
    return {part.strip() for part in str(vr).split(" or ") if part.strip()}


def _vr_compatible(file_parts: set[str], dict_parts: set[str]) -> bool:
    if file_parts & dict_parts:
        return True
    return any(file_parts & group and dict_parts & group for group in DICOM_VR_COMPAT_GROUPS)


def _classify(tag: Any, elem: Any, *, is_top_level: bool) -> str:
    """Returns the allow-list action for one DICOM element (PS3.15 Basic Profile)."""
    from pydicom.datadict import dictionary_VR

    if tag.is_private:
        return "remove:private_tag"
    if _is_overlay_or_curve(tag):
        return "remove:curve_or_overlay"
    kw = elem.keyword
    file_parts = _vr_parts(elem.VR)
    if not kw:
        return "remove:unknown_tag"
    if "UN" in file_parts:
        return "remove:unknown_vr"
    try:
        dict_parts = _vr_parts(dictionary_VR(tag))
    except KeyError:
        return "remove:unknown_tag"
    if not _vr_compatible(file_parts, dict_parts):
        # A file VR that does not match the standard can hide text as CS, IS or DS.
        return "remove:vr_mismatch"
    vr_parts = file_parts | dict_parts

    if tag.group in DICOM_NON_IMAGE_GROUPS and kw not in DICOM_NON_IMAGE_GROUP_KEEP_KEYWORDS:
        return "remove:removed_tag"
    if kw == "PatientName":
        return "token_name" if is_top_level else "remove:person_name"
    if kw == "PatientID":
        return "token_id" if is_top_level else "remove:removed_tag"
    if kw == "StudyID":
        return "token_study" if is_top_level else "remove:removed_tag"
    if kw == "PatientAge":
        return "age" if is_top_level else "remove:removed_tag"
    if kw == "PatientSex":
        return "sex" if is_top_level else "remove:removed_tag"
    if kw in DICOM_REMOVE_KEYWORDS or kw.endswith("Comments") or kw.endswith("Comment"):
        return "remove:removed_tag"

    if "PN" in vr_parts:
        return "remove:person_name"
    if "SQ" in vr_parts:
        return "sequence" if kw in DICOM_KEEP_SEQUENCE_KEYWORDS else "remove:removed_sequence"
    if "DA" in vr_parts:
        return "date"
    if "TM" in vr_parts:
        return "time"
    if "DT" in vr_parts:
        return "datetime"
    if "UI" in vr_parts:
        return "uid_keep" if kw in DICOM_UID_KEEP_KEYWORDS else "uid"
    if vr_parts & DICOM_TEXT_VRS:
        return "text" if kw in DICOM_KEEP_TEXT_KEYWORDS else "remove:removed_text"
    if vr_parts & DICOM_BINARY_VRS:
        return _ACTION_KEEP if kw in DICOM_KEEP_BINARY_KEYWORDS else "remove:removed_binary"
    if "AS" in vr_parts:
        return "remove:removed_tag"
    if "CS" in vr_parts:
        return "code"
    if vr_parts & {"IS", "DS"}:
        return "number_string"
    # Binary numbers (US, SS, UL, SL, FL, FD, AT, UV, SV) stay.
    return _ACTION_KEEP


def _scrub_dataset(
    ds: Any,
    tokens: TokenStore,
    *,
    day_shift: int,
    time_shift: int,
    anchor_carry: int,
    keep_age_bucket: bool,
    is_top_level: bool,
    counts: dict[str, int],
) -> None:
    """Keeps only allow-listed elements and replaces identifiers, also inside sequences."""
    # Computes paired DA + TM values first, from the original values.
    pair_values: dict[str, str] = {}
    for tm_kw, da_kw in _date_time_pairs(ds).items():
        shifted = _shift_pair(str(ds[da_kw].value), str(ds[tm_kw].value), day_shift, time_shift)
        if shifted is not None:
            pair_values[da_kw], pair_values[tm_kw] = shifted

    for tag in list(ds.keys()):
        elem = ds[tag]
        action = _classify(tag, elem, is_top_level=is_top_level)

        if action.startswith("remove:"):
            del ds[tag]
            _add_count(counts, action[len("remove:"):])
            continue

        if action == "token_name":
            raw_name = str(elem.value).strip()
            elem.value = tokens.tokenize(raw_name, "name") if raw_name else ""
            _add_count(counts, "patient_name")
        elif action == "token_id":
            raw_id = str(elem.value).strip()
            elem.value = tokens.tokenize(raw_id, "id") if raw_id else ""
            _add_count(counts, "patient_id")
        elif action == "token_study":
            raw_sid = str(elem.value).strip()
            elem.value = tokens.tokenize(raw_sid, "study") if raw_sid else ""
            _add_count(counts, "study_id")
        elif action == "age":
            bucket = _bucket_age(str(elem.value)) if keep_age_bucket else None
            if bucket is not None:
                elem.value = bucket
                _add_count(counts, "age_bucketed")
            else:
                del ds[tag]
                _add_count(counts, "removed_tag")
        elif action == "sex":
            if str(elem.value).strip().upper() not in DICOM_VALID_SEX_VALUES:
                del ds[tag]
                _add_count(counts, "removed_tag")
        elif action == "sequence":
            for item in elem.value:
                _scrub_dataset(
                    item,
                    tokens,
                    day_shift=day_shift,
                    time_shift=time_shift,
                    anchor_carry=anchor_carry,
                    keep_age_bucket=keep_age_bucket,
                    is_top_level=False,
                    counts=counts,
                )
        elif action in ("date", "time", "datetime"):
            if elem.value is None or str(elem.value).strip() == "":
                continue
            if elem.keyword in pair_values:
                shifted: Any = pair_values[elem.keyword]
            elif action == "date":
                shifted = _apply_multi(elem.value, lambda v: _shift_da(v, day_shift + anchor_carry))
            elif action == "time":
                shifted = _apply_multi(elem.value, lambda v: _shift_tm(v, time_shift))
            else:
                shifted = _apply_multi(
                    elem.value, lambda v: _shift_dt(v, day_shift, time_shift, anchor_carry)
                )
            values = shifted if isinstance(shifted, list) else [shifted]
            if any(v == "" for v in values):
                # Removes a value that does not parse, because the code cannot shift it.
                del ds[tag]
                _add_count(counts, "removed_tag")
            else:
                elem.value = shifted
                _add_count(counts, f"{action}_shifted")
        elif action in ("uid", "uid_keep"):
            keyword = elem.keyword

            def _map_uid(u: str) -> str:
                cleaned = u.strip()
                if not cleaned:
                    return cleaned
                if action == "uid_keep" and _kept_uid_ok(keyword, cleaned):
                    return cleaned
                # Instance UIDs ("uid") are always mapped, also under 2.25: an
                # original 2.25 UID identifies the source study as well.
                # A kept UID that is a private OID or malformed is mapped too.
                _add_count(counts, "uid_replaced")
                return tokens.uid_for(cleaned)

            if elem.value is not None:
                elem.value = _apply_multi(elem.value, _map_uid)
        # "text", "code", "number_string", "keep": the element stays.
        # The second scan checks the kept text; a hit quarantines the file.


def _add_deid_markers(ds: Any, *, keep_age_bucket: bool) -> None:
    """Writes PatientIdentityRemoved and DeidentificationMethodCodeSequence."""
    pydicom = _require_pydicom()
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence as DicomSequence

    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "cmr.deid Basic Application Level Confidentiality Profile"

    codes = [
        ("113100", "DCM", "Basic Application Confidentiality Profile"),
        ("113107", "DCM", "Retain Longitudinal Temporal Information Modified Dates Option"),
    ]
    if keep_age_bucket:
        codes.append(("113108", "DCM", "Retain Patient Characteristics Option"))

    seq_items = []
    for code_val, scheme, meaning in codes:
        item = Dataset()
        item.CodeValue = code_val
        item.CodingSchemeDesignator = scheme
        item.CodeMeaning = meaning
        seq_items.append(item)
    ds.DeidentificationMethodCodeSequence = DicomSequence(seq_items)
    _ = pydicom


def _clean_file_meta(ds: Any, tokens: TokenStore, counts: dict[str, int]) -> None:
    """Keeps only allow-listed file meta elements and sets fixed implementation values."""
    file_meta = getattr(ds, "file_meta", None)
    if file_meta is None:
        return
    for tag in list(file_meta.keys()):
        elem = file_meta[tag]
        if tag.is_private or elem.keyword not in DICOM_FILE_META_KEEP_KEYWORDS:
            del file_meta[tag]
            _add_count(counts, "removed_tag")
    if "SOPInstanceUID" in ds and str(ds.SOPInstanceUID).strip():
        file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    elif "MediaStorageSOPInstanceUID" in file_meta:
        original = str(file_meta.MediaStorageSOPInstanceUID).strip()
        if original:
            file_meta.MediaStorageSOPInstanceUID = tokens.uid_for(original)
            _add_count(counts, "uid_replaced")
    if "SOPClassUID" in ds and str(ds.SOPClassUID).strip():
        file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    elif "MediaStorageSOPClassUID" in file_meta:
        original = str(file_meta.MediaStorageSOPClassUID).strip()
        if original and not _kept_uid_ok("MediaStorageSOPClassUID", original):
            file_meta.MediaStorageSOPClassUID = tokens.uid_for(original)
            _add_count(counts, "uid_replaced")
    file_meta.ImplementationClassUID = _DEID_IMPLEMENTATION_UID
    file_meta.ImplementationVersionName = _DEID_VERSION_NAME


def _format_instance_number(ds: Any) -> str:
    """Formats InstanceNumber as a zero-padded integer string."""
    raw = ds.get("InstanceNumber", None)
    try:
        num = int(str(raw).strip())
        if num >= 0:
            return f"{num:04d}"
    except (TypeError, ValueError):
        pass
    return "0000"


def _save_dicom(ds: Any, path: Path) -> None:
    """Writes a DICOM dataset in Part 10 format across pydicom versions."""
    pydicom = _require_pydicom()
    try:
        pydicom.dcmwrite(str(path), ds, enforce_file_format=True)
    except TypeError:
        pydicom.dcmwrite(str(path), ds, write_like_original=False)


def _prepare_dicom(
    src_path: Path,
    tokens: TokenStore,
    *,
    source_key: str,
    keep_age_bucket: bool,
) -> tuple[Any, str, str, str, dict[str, int], list[str]]:
    """Reads and scrubs one DICOM file. Returns the dataset and its output name parts."""
    ds = _read_dicom_strict(src_path)

    orig_patient_id = str(ds.get("PatientID", "")).strip()
    orig_patient_name = str(ds.get("PatientName", "")).strip()
    orig_study_uid = str(ds.get("StudyInstanceUID", "")).strip()
    orig_series_uid = str(ds.get("SeriesInstanceUID", "")).strip()

    patient_key = orig_patient_id or orig_patient_name or orig_study_uid or source_key
    case_token = tokens.tokenize(patient_key, "id")
    series_tok = tokens.series_token(orig_series_uid or source_key)
    inst_str = _format_instance_number(ds)

    day_shift = tokens.date_shift_days(patient_key)
    time_shift = tokens.time_shift_seconds(patient_key)

    if _pixel_text_segments(ds):
        # Writes nothing when JPEG COM or APPn segments of the pixel data hold text.
        raise DicomIntegrityError("pixel_data_text_segment")

    review_reasons: list[str] = []
    if _needs_pixel_text_review(ds):
        review_reasons.append(DICOM_REVIEW_PIXEL_TEXT)
    if _pixel_bits_outside_stored(ds):
        review_reasons.append(DICOM_REVIEW_PIXEL_BITS)

    counts: dict[str, int] = {}
    _scrub_dataset(
        ds,
        tokens,
        day_shift=day_shift,
        time_shift=time_shift,
        anchor_carry=_anchor_carry(ds, time_shift),
        keep_age_bucket=keep_age_bucket,
        is_top_level=True,
        counts=counts,
    )
    _add_deid_markers(ds, keep_age_bucket=keep_age_bucket)
    _clean_file_meta(ds, tokens, counts)
    # Clears the 128-byte preamble, because some tools put patient data there.
    ds.preamble = b"\x00" * 128
    return ds, case_token, series_tok, inst_str, counts, review_reasons


def _write_dicom_atomic(ds: Any, case_dir: Path, series_tok: str, inst_str: str) -> Path:
    """Writes the dataset to a free IM-<series_token>-<instance>.dcm name in case_dir."""
    case_dir.mkdir(parents=True, exist_ok=True)
    candidate = case_dir / f"IM-{series_tok}-{inst_str}.dcm"
    counter = 1
    while candidate.exists():
        candidate = case_dir / f"IM-{series_tok}-{inst_str}_{counter}.dcm"
        counter += 1
    tmp_path = case_dir / f".tmp-{secrets.token_hex(6)}.dcm"
    try:
        with _strict_pydicom(relax_reading=False):
            _save_dicom(ds, tmp_path)
        os.replace(tmp_path, candidate)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return candidate


def _standard_code_value(item: Any) -> bool:
    """Returns True for a CodeValue with a standard scheme and the scheme's code shape."""
    scheme = str(item.get("CodingSchemeDesignator", "") or "").strip()
    value = str(item.get("CodeValue", "") or "").strip()
    shape = DICOM_STANDARD_CODE_SHAPES.get(scheme)
    return bool(shape is not None and shape.fullmatch(value))


def _valid_temporal(action: str, elem: Any) -> bool:
    """Returns True when every value of a DA, TM, or DT element has the DICOM form."""
    if elem.value is None:
        return True
    values = list(elem.value) if elem.VM > 1 else [elem.value]
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        if action == "date" and _parse_da(text) is None:
            return False
        if action == "time" and _parse_tm(text) is None:
            return False
        if action == "datetime" and _shift_dt(text, 0, 0, 0) == "":
            return False
    return True


def _check_dataset(
    ds: Any,
    counts: dict[str, int],
    *,
    is_top_level: bool,
    keep_age_bucket: bool,
    dict_re: Any,
) -> None:
    """Applies the allow list to all elements, also inside sequences, and reports each element that is not allowed."""
    standard_code = _standard_code_value(ds)
    for tag in ds.keys():
        elem = ds[tag]
        action = _classify(tag, elem, is_top_level=is_top_level)

        if action.startswith("remove:"):
            # Counts every element outside the allow list as a hit, also an empty one.
            _add_count(counts, action[len("remove:"):])
            continue

        if action in ("token_name", "token_id", "token_study"):
            val = str(elem.value).strip()
            if val and not is_token(val):
                names = {"token_name": "patient_name", "token_id": "patient_id"}
                _add_count(counts, names.get(action, "study_id"))
        elif action == "age":
            val = str(elem.value).strip()
            if val and not (keep_age_bucket and DICOM_AGE_BUCKET_RE.fullmatch(val)):
                _add_count(counts, "patient_age")
        elif action == "sex":
            if str(elem.value).strip().upper() not in DICOM_VALID_SEX_VALUES:
                _add_count(counts, "patient_sex_text")
        elif action == "sequence":
            # Skips the name check here, because the tool writes DeidentificationMethodCodeSequence.
            item_re = None if elem.keyword in _TOOL_WRITTEN_KEYWORDS else dict_re
            for item in elem.value:
                _check_dataset(
                    item,
                    counts,
                    is_top_level=False,
                    keep_age_bucket=keep_age_bucket,
                    dict_re=item_re,
                )
        elif action in ("date", "time", "datetime"):
            if not _valid_temporal(action, elem):
                _add_count(counts, "bad_temporal_value")
        elif action in ("uid", "uid_keep"):
            for text in _uid_values(elem):
                if not text:
                    continue
                ok = _kept_uid_ok(elem.keyword, text) if action == "uid_keep" else _mapped_uid_ok(text)
                if not ok:
                    _add_count(counts, "uid_not_replaced")
        elif action in _ALWAYS_SCANNED_ACTIONS:
            if elem.keyword == "CodeValue" and standard_code:
                continue
            if elem.keyword in _TOOL_WRITTEN_KEYWORDS:
                continue
            values = list(elem.value) if elem.VM > 1 else [elem.value]
            text_val = "\\".join(str(v) for v in values if v is not None).strip()
            # Code strings (CS) hold defined terms such as YES or PRIMARY.
            # The check matches identifier patterns there, not batch names.
            names_re = None if action == "code" else dict_re
            if text_val and not is_token(text_val):
                for key, value in check_string(text_val, dict_pattern=names_re).items():
                    _add_count(counts, key, value)


def _check_dicom_dataset(
    ds: Any,
    *,
    name_dict: Sequence[str] = (),
    keep_age_bucket: bool = False,
) -> dict[str, int]:
    """Scans a read dataset for elements outside the allow list or missing markers."""
    counts: dict[str, int] = {}

    preamble = getattr(ds, "preamble", None)
    if preamble and any(preamble):
        _add_count(counts, "dicom_preamble")
    _add_count(counts, "pixel_data_text_segment", _pixel_text_segments(ds))
    if _pixel_bits_outside_stored(ds):
        _add_count(counts, "pixel_bits_outside_stored")
    if str(ds.get("PatientIdentityRemoved", "")).strip().upper() != "YES":
        _add_count(counts, "missing_deid_marker")
    method_seq = ds.get("DeidentificationMethodCodeSequence", None)
    if not method_seq or len(method_seq) == 0:
        _add_count(counts, "missing_deid_method")

    file_meta = getattr(ds, "file_meta", None)
    if file_meta is not None:
        for tag in file_meta.keys():
            elem = file_meta[tag]
            if tag.is_private or elem.keyword not in DICOM_FILE_META_KEEP_KEYWORDS:
                _add_count(counts, "forbidden_file_meta_tag")
        # Instance and implementation UIDs: local 2.25 root. Class and syntax: standard root.
        for keyword in ("MediaStorageSOPInstanceUID", "ImplementationClassUID"):
            value = str(file_meta.get(keyword, "") or "").strip()
            if value and not _mapped_uid_ok(value):
                _add_count(counts, "uid_not_replaced")
        for keyword in ("MediaStorageSOPClassUID", "TransferSyntaxUID"):
            value = str(file_meta.get(keyword, "") or "").strip()
            if value and not _kept_uid_ok(keyword, value):
                _add_count(counts, "uid_not_replaced")
        version = str(file_meta.get("ImplementationVersionName", "") or "").strip()
        if version and version != _DEID_VERSION_NAME:
            _add_count(counts, "file_meta_text")

    dict_re = compile_dict_pattern(name_dict)
    _check_dataset(
        ds,
        counts,
        is_top_level=True,
        keep_age_bucket=keep_age_bucket,
        dict_re=dict_re,
    )
    return counts


def deid_dicom_file(
    src_path: Path,
    out_dir: Path | None,
    tokens: TokenStore,
    *,
    source_key: str,
    keep_age_bucket: bool = False,
    dry_run: bool = False,
) -> tuple[Path | None, dict[str, int], list[str]]:
    """De-identifies one DICOM file and write IM-<series_token>-<instance_number>.dcm.

    Fails closed: a damaged file or any pydicom warning raises and writes nothing.
    """
    with _strict_pydicom(relax_reading=True):
        ds, case_token, series_tok, inst_str, counts, reasons = _prepare_dicom(
            src_path,
            tokens,
            source_key=source_key,
            keep_age_bucket=keep_age_bucket,
        )
    out_path: Path | None = None
    if out_dir is not None:
        case_dir = out_dir / case_token
        if dry_run:
            out_path = case_dir / f"IM-{series_tok}-{inst_str}.dcm"
        else:
            out_path = _write_dicom_atomic(ds, case_dir, series_tok, inst_str)
    return out_path, counts, reasons


def check_dicom_file(
    path: Path,
    *,
    name_dict: Sequence[str] = (),
    keep_age_bucket: bool = False,
) -> dict[str, int]:
    """Scans a DICOM file with the same allow list that the scrub uses.

    A damaged file raises, so the caller reports it as unreadable.
    """
    with _strict_pydicom(relax_reading=True):
        ds = _read_dicom_strict(path)
        return _check_dicom_dataset(ds, name_dict=name_dict, keep_age_bucket=keep_age_bucket)


def dicom_name_parts(path: Path) -> set[str]:
    """Returns PatientName and its parts (split at ^, =, and spaces) for batch name checks.

    The values stay in memory only. A file that does not read gives an empty set.
    """
    pydicom = _require_pydicom()
    try:
        with _strict_pydicom(relax_reading=True):
            ds = pydicom.dcmread(str(path), force=False, stop_before_pixels=True)
            raw = str(ds.get("PatientName", "") or "").strip()
    except Exception:
        return set()
    if not raw or is_token(raw):
        return set()
    from cmr.deid.text import plausible_name

    parts = {part for part in re.split(r"[\^=\s]+", raw) if plausible_name(part)}
    full = " ".join(part for part in re.split(r"[\^=\s]+", raw) if part)
    if plausible_name(full):
        parts.add(full)
    return parts
