"""Reads DICOM input: catalogues series, chooses a short-axis cine series, and builds volumes.

Rules for this module:
- Read DICOM only through pydicom. Never run or import anything from the input files.
- Read headers with a fixed tag list. The module never loads patient tags (name, id, birth date).
- Zip members and folder entries pass a safe-path check before any read.
- Arrays follow the project convention array[i, j, k, t]: i = DICOM column, j = DICOM row.
- Error messages never hold the input path, zip member names, SeriesInstanceUID, or SeriesDescription.
- A short hash label names a series (for example "s-3f9a1c"). The user passes it to --series.

Not supported: Enhanced multi-frame MR (one file with many frames). The module skips and counts such files.

Geometry rules (LPS patient coordinates, x = left, y = posterior, z = superior):
- u_i = ImageOrientationPatient[0:3] (direction of growing column index). u_j = [3:6] (growing row
  index). The slice normal is n = u_i x u_j. The module sorts slices by growing position along n.
- Apex prior: the base-to-apex axis of a normal heart points to the patient left, anterior, and inferior.
  Thus apex = (+1, -1, -1) / sqrt(3).
- A short-axis stack has n close to the long axis, so |n . apex| is large.
- A long-axis stack contains the long axis, so |n . apex| is near 0.
- The prior is rough (the real axis varies by about 30 degrees), so the limit is wide.
  The limit 0.6 accepts a stack and decides handedness from the header.
- The prior fails for a right-sided heart or situs inversus.
- Handedness: an array shown with i to the right and j downward is seen along +n.
- The usual short-axis view (ACDC) is seen from the apex toward the base. So n must point toward the base: n . apex < 0.
- If n . apex > 0, the image is seen from the base and needs an in-plane mirror.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import io
import os
from pathlib import Path
import re
from typing import Any, BinaryIO
import warnings
import zipfile

import numpy as np

DICOM_EXTENSIONS = {".dcm", ".ima"}
MIN_SLICE_POSITIONS = 5
MIN_PHASES = 8
POSITION_TOL_MM = 0.5
GAP_FACTOR = 1.5
ORIENTATION_TOL_DEG = 2.0
MAX_FILES = 100_000
MAX_FILE_BYTES = 64 * 1024 * 1024  # one image file
MAX_TOTAL_BYTES = 8 * 1024 * 1024 * 1024  # all members of one zip file
MAX_CINE_TRIGGER_SPAN_MS = 2500.0  # a cine covers one heartbeat; perfusion series span tens of seconds
APEX_PRIOR = np.array([1.0, -1.0, -1.0]) / np.sqrt(3.0)
MIN_AXIS_COS = 0.6  # |n . apex| needed for a short-axis stack
PARALLEL_COS = 0.9  # two stacks with |cos| above this are parallel
PERPENDICULAR_MARGIN = 0.2

# Only these tags are read. Patient tags are not in the list on purpose.
HEADER_TAGS = (
    "SOPClassUID",
    "Modality",
    "ImageType",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "SeriesDescription",
    "ProtocolName",
    "SeriesNumber",
    "InstanceNumber",
    "Rows",
    "Columns",
    "NumberOfFrames",
    "PixelSpacing",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "SliceLocation",
    "TriggerTime",
    "TemporalPositionIdentifier",
)
# Tags needed to decode the pixels. Patient tags are not in the list.
PIXEL_TAGS = (
    "Rows",
    "Columns",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "PlanarConfiguration",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "NumberOfFrames",
    "RescaleSlope",
    "RescaleIntercept",
    "PixelData",
)
# Storage classes that carry no usable image pixels for this project.
NON_IMAGE_SOP_PREFIXES = (
    "1.2.840.10008.5.1.4.1.1.88",  # structured reports
    "1.2.840.10008.5.1.4.1.1.104",  # encapsulated documents
    "1.2.840.10008.5.1.4.1.1.66",  # raw data, registration, segmentation
    "1.2.840.10008.5.1.4.1.1.11",  # presentation states
    "1.2.840.10008.5.1.4.1.1.9",  # waveforms
)


class UnsafePathError(ValueError):
    """Signals a zip member or folder entry with an unsafe path."""


class NoCineSeriesError(ValueError):
    """Signals that no short-axis cine series can be chosen."""


class VolumeBuildError(ValueError):
    """Signals that the images of a series cannot form a regular 4D volume."""


def _require_pydicom() -> Any:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "DICOM input needs the optional package pydicom. Install it with: uv sync --extra dicom"
        ) from exc
    return pydicom


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageRecord:
    """Holds header facts of one DICOM image. The ref points into the source."""

    ref: str
    instance_number: int | None
    trigger_time: float | None
    ipp: tuple[float, float, float]
    iop: tuple[float, float, float, float, float, float]
    rows: int
    cols: int
    pixel_spacing: tuple[float, float]
    position: float  # distance along the slice normal, in mm


@dataclass
class SeriesInfo:
    """Holds one DICOM series with geometry facts and the reasons for rejection."""

    uid: str
    study_uid: str
    description: str
    series_number: int | None
    records: list[ImageRecord] = field(default_factory=list)
    n_positions: int = 0
    phases_per_position: list[int] = field(default_factory=list)
    n_phases: int = 0
    slice_step_mm: float | None = None
    pixel_spacing: tuple[float, float] | None = None
    matrix: tuple[int, int] | None = None
    reject_reasons: list[str] = field(default_factory=list)
    protocol: str = ""
    normal: tuple[float, float, float] | None = None
    n_dot_apex: float | None = None
    trigger_span_ms: float | None = None

    @property
    def is_candidate(self) -> bool:
        return not self.reject_reasons

    @property
    def label(self) -> str:
        """Returns a short hash label for messages. It replaces the UID and the description."""
        return "s-" + hashlib.sha256(self.uid.encode("utf-8")).hexdigest()[:6]

    def summary(self) -> dict[str, Any]:
        """Returns facts without patient data. The UID stays out of case outputs."""
        return {
            "n_images": len(self.records),
            "n_slice_positions": self.n_positions,
            "n_phases": self.n_phases,
            "slice_step_mm": self.slice_step_mm,
            "pixel_spacing_mm": list(self.pixel_spacing) if self.pixel_spacing else None,
            "matrix": list(self.matrix) if self.matrix else None,
            "reject_reasons": list(self.reject_reasons),
        }


@dataclass
class CineVolume:
    """Holds a cine volume from DICOM or NIfTI. data has shape (i, j, k, t)."""

    data: np.ndarray
    spacing_mm: tuple[float, float, float]
    affine: np.ndarray
    source_kind: str
    case_id: str
    series_summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # In-memory lookup only: instance_numbers[k, t] is the DICOM InstanceNumber (or -1).
    instance_numbers: np.ndarray | None = None

    @property
    def n_phases(self) -> int:
        return int(self.data.shape[3])

    @property
    def n_slices(self) -> int:
        return int(self.data.shape[2])


# ---------------------------------------------------------------------------
# Safe path handling and sources
# ---------------------------------------------------------------------------


def safe_member_name(name: str) -> str:
    """Returns a clean relative posix name or raise UnsafePathError."""
    message = "Unsafe path in the input (absolute path, '..', backslash, drive letter, or empty name)"
    if not name or "\x00" in name:
        raise UnsafePathError(message)
    if "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise UnsafePathError(message)
    parts = name.split("/")
    if any(part == ".." for part in parts):
        raise UnsafePathError(message)
    return "/".join(part for part in parts if part not in ("", "."))


def _is_hidden(name: str) -> bool:
    parts = name.split("/")
    return parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts)


class DicomSource:
    """Gives a read-only view on a folder tree, a zip file, or a single file."""

    def __init__(self, kind: str, root: Path, refs: list[str], zf: zipfile.ZipFile | None = None) -> None:
        self.kind = kind
        self.root = root
        self.refs = refs
        self._zf = zf
        self._owns_zip = True

    def size(self, ref: str) -> int:
        """Returns the file size in bytes from the file system or the zip directory. It reads no data."""
        if self._zf is not None:
            return self._zf.getinfo(ref).file_size
        return (self.root / ref).stat().st_size

    def read_head(self, ref: str, n: int = 132) -> bytes:
        """Reads the first n bytes of a file."""
        if self._zf is not None:
            with self._zf.open(ref) as fh:
                return fh.read(n)
        with (self.root / ref).open("rb") as fh:
            return fh.read(n)

    def read_bytes(self, ref: str) -> bytes:
        if self.size(ref) > MAX_FILE_BYTES:
            raise ValueError(f"A file is larger than the limit of {MAX_FILE_BYTES} bytes")
        if self._zf is not None:
            return self._zf.read(ref)
        return (self.root / ref).read_bytes()

    def open(self, ref: str) -> BinaryIO:
        return io.BytesIO(self.read_bytes(ref))

    def subset(self, prefix: str) -> "DicomSource":
        """Returns a view that holds only the entries below one folder prefix (shares the zip handle)."""
        clean = safe_member_name(prefix).rstrip("/") + "/"
        refs = [r for r in self.refs if r.startswith(clean)]
        view = DicomSource(self.kind, self.root, refs, self._zf)
        view._owns_zip = False
        return view

    def close(self) -> None:
        if self._zf is not None and self._owns_zip:
            self._zf.close()
            self._zf = None

    def __enter__(self) -> "DicomSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_source(path: Path | str) -> DicomSource:
    """Opens a folder, a zip file, or one file. Raises UnsafePathError for unsafe zip members."""
    p = Path(path)
    if p.is_dir():
        refs: list[str] = []
        root = p.resolve()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__MACOSX")
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                if fname.startswith(".") or full.is_symlink() or not full.is_file():
                    continue
                refs.append(full.relative_to(root).as_posix())
                if len(refs) > MAX_FILES:
                    raise ValueError(f"Too many files in the input folder (limit {MAX_FILES})")
        return DicomSource("folder", root, refs)
    if p.is_file() and zipfile.is_zipfile(p):
        zf = zipfile.ZipFile(p)
        refs = []
        total = 0
        try:
            for info in zf.infolist():
                clean = safe_member_name(info.filename)
                if info.is_dir() or not clean or _is_hidden(clean):
                    continue
                total += info.file_size
                if total > MAX_TOTAL_BYTES or len(refs) >= MAX_FILES:
                    raise ValueError("Archive is too large")
                if clean != info.filename:
                    raise UnsafePathError("Unsafe path in the input (not a clean relative name)")
                refs.append(info.filename)
        except Exception:
            zf.close()
            raise
        return DicomSource("zip", p.resolve(), sorted(refs), zf)
    if p.is_file():
        if p.is_symlink():
            raise UnsafePathError("Symbolic links are not accepted as input")
        return DicomSource("file", p.resolve().parent, [p.name])
    raise FileNotFoundError("Input path not found")


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


def _float_list(value: Any, n: int) -> tuple[float, ...] | None:
    try:
        out = tuple(float(x) for x in value)
    except (TypeError, ValueError):
        return None
    if len(out) != n or not all(np.isfinite(out)):
        return None
    return out


def _normal(iop: tuple[float, ...]) -> np.ndarray:
    row = np.asarray(iop[:3], dtype=float)
    col = np.asarray(iop[3:], dtype=float)
    n = np.cross(row, col)
    norm = np.linalg.norm(n)
    return n / norm if norm > 0 else n


def _read_header(source: DicomSource, ref: str) -> tuple[ImageRecord | None, dict[str, Any] | None, str | None]:
    """Returns (record, series_facts, skip_reason). The function sets record or skip_reason."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pydicom warns about odd UID text in some exports
        return _read_header_impl(source, ref)


def _read_header_impl(source: DicomSource, ref: str) -> tuple[ImageRecord | None, dict[str, Any] | None, str | None]:
    pydicom = _require_pydicom()

    # Cheap checks first: file size from the directory, then the 132-byte preamble test
    # (the same test as pydicom.misc.is_dicom). The whole file is read only after both pass.
    ext = os.path.splitext(ref)[1].lower()
    try:
        if source.size(ref) > MAX_FILE_BYTES:
            return None, None, "file_too_large"
        head = source.read_head(ref, 132)
        if ext not in DICOM_EXTENSIONS and head[128:132] != b"DICM":
            return None, None, "not_dicom"
        data = source.read_bytes(ref)
    except OSError:
        return None, None, "unreadable"
    try:
        ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, specific_tags=list(HEADER_TAGS))
    except Exception:  # pydicom raises several error types for damaged files
        return None, None, "not_dicom"

    sop = str(ds.get("SOPClassUID", ""))
    if sop.startswith(NON_IMAGE_SOP_PREFIXES) or "Rows" not in ds or "Columns" not in ds:
        return None, None, "non_image_object"
    image_type = [str(x).upper() for x in ds.get("ImageType", [])]
    if "LOCALIZER" in image_type:
        return None, None, "localizer"
    if int(ds.get("NumberOfFrames", 1) or 1) > 1:
        return None, None, "multiframe_not_supported"

    iop = _float_list(ds.get("ImageOrientationPatient"), 6)
    ipp = _float_list(ds.get("ImagePositionPatient"), 3)
    spacing = _float_list(ds.get("PixelSpacing"), 2)
    if iop is None or ipp is None or spacing is None or not str(ds.get("SeriesInstanceUID", "")):
        return None, None, "missing_geometry"
    normal = _normal(iop)
    if not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
        return None, None, "missing_geometry"

    trigger = ds.get("TriggerTime")
    inst = ds.get("InstanceNumber")
    record = ImageRecord(
        ref=ref,
        instance_number=int(inst) if inst is not None else None,
        trigger_time=float(trigger) if trigger is not None else None,
        ipp=ipp,  # type: ignore[arg-type]
        iop=iop,  # type: ignore[arg-type]
        rows=int(ds.Rows),
        cols=int(ds.Columns),
        pixel_spacing=(spacing[0], spacing[1]),
        position=float(np.dot(np.asarray(ipp), normal)),
    )
    number = ds.get("SeriesNumber")
    series_number = int(number) if number is not None else None
    uid = str(ds.SeriesInstanceUID)
    # Some exports reuse one SeriesInstanceUID for all series of a study (seen in real data).
    # The series number then splits them. The series key is "<uid>#<number>".
    facts = {
        "uid": uid if series_number is None else f"{uid}#{series_number}",
        "study_uid": str(ds.get("StudyInstanceUID", "")),
        "description": str(ds.get("SeriesDescription", ""))[:60],
        "protocol": str(ds.get("ProtocolName", ""))[:60],
        "series_number": series_number,
    }
    return record, facts, None


def _cluster_positions(values: list[float]) -> list[list[int]]:
    """Groups sorted positions. Returns the member indices (into values) of each cluster."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters: list[list[int]] = []
    for idx in order:
        if clusters and values[idx] - values[clusters[-1][-1]] <= POSITION_TOL_MM:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def _analyse_series(info: SeriesInfo) -> None:
    """Fills the derived facts and the reject reasons of a series."""
    recs = info.records
    reasons = info.reject_reasons
    positions = [r.position for r in recs]
    clusters = _cluster_positions(positions)
    info.n_positions = len(clusters)
    info.phases_per_position = [len(c) for c in clusters]
    info.n_phases = min(info.phases_per_position) if clusters else 0

    centers = [float(np.mean([positions[i] for i in c])) for c in clusters]
    if len(centers) > 1:
        info.slice_step_mm = float(np.median(np.diff(centers)))

    spacings = {(round(r.pixel_spacing[0], 4), round(r.pixel_spacing[1], 4)) for r in recs}
    matrices = {(r.rows, r.cols) for r in recs}
    if len(spacings) == 1:
        info.pixel_spacing = next(iter(spacings))
    if len(matrices) == 1:
        info.matrix = next(iter(matrices))

    ref_iop = np.asarray(recs[0].iop)
    ref_n = _normal(recs[0].iop)
    cos_tol = np.cos(np.radians(ORIENTATION_TOL_DEG))
    mixed = False
    for r in recs:
        n = _normal(r.iop)
        row_dot = float(np.dot(np.asarray(r.iop[:3]), ref_iop[:3]))
        if float(np.dot(n, ref_n)) < cos_tol or row_dot < cos_tol:
            mixed = True
            break

    info.normal = tuple(float(x) for x in ref_n)  # type: ignore[assignment]
    info.n_dot_apex = float(np.dot(ref_n, APEX_PRIOR))
    spans = []
    for c in clusters:
        times = [recs[i].trigger_time for i in c]
        if None not in times and len(times) > 1:
            spans.append(max(times) - min(times))  # type: ignore[type-var]
    info.trigger_span_ms = max(spans) if spans else None

    if info.n_positions < MIN_SLICE_POSITIONS:
        reasons.append(f"too_few_slice_positions({info.n_positions}<{MIN_SLICE_POSITIONS})")
    if info.n_phases < MIN_PHASES:
        reasons.append(f"too_few_phases({info.n_phases}<{MIN_PHASES})")
    if info.trigger_span_ms is not None and info.trigger_span_ms > MAX_CINE_TRIGGER_SPAN_MS:
        reasons.append("not_cine_trigger_span_over_one_heartbeat")
    if mixed:
        reasons.append("mixed_orientation")
    if len(spacings) > 1:
        reasons.append("mixed_pixel_spacing")
    if len(matrices) > 1:
        reasons.append("mixed_matrix_size")
    # Two images with the same position and time (for example magnitude and phase) break the cine layout.
    for c in clusters:
        times = [recs[i].trigger_time for i in c]
        insts = [recs[i].instance_number for i in c]
        if (None not in times and len({round(t, 2) for t in times}) < len(times)) or (
            None in times and None not in insts and len(set(insts)) < len(insts)
        ):
            reasons.append("duplicate_images_per_position")
            break


@dataclass
class DicomCatalogue:
    """Holds all series found in an input, plus counts of skipped files."""

    series: list[SeriesInfo]
    skipped: dict[str, int]
    n_files: int

    def candidates(self) -> list[SeriesInfo]:
        return [s for s in self.series if s.is_candidate]

    def describe(self) -> str:
        """Lists all series with the facts a user needs to pick one."""
        lines = []
        for s in self.series:
            state = "candidate" if s.is_candidate else "rejected: " + ", ".join(s.reject_reasons)
            lines.append(
                f"series {s.label} images={len(s.records)} "
                f"positions={s.n_positions} phases={s.n_phases} -> {state}"
            )
        if self.skipped:
            lines.append("skipped files: " + ", ".join(f"{k}={v}" for k, v in sorted(self.skipped.items())))
        return "\n".join(lines) if lines else "no DICOM images found"


def catalogue_source(source: DicomSource, *, only_series: str | None = None) -> DicomCatalogue:
    """Reads all headers of a source and group them by SeriesInstanceUID."""
    skipped: Counter[str] = Counter()
    by_uid: dict[str, SeriesInfo] = {}
    for ref in source.refs:
        record, facts, reason = _read_header(source, ref)
        if record is None or facts is None:
            skipped[reason or "not_dicom"] += 1
            continue
        if only_series is not None and facts["uid"] != only_series:
            continue
        info = by_uid.get(facts["uid"])
        if info is None:
            info = SeriesInfo(
                uid=facts["uid"],
                study_uid=facts["study_uid"],
                description=facts["description"],
                series_number=facts["series_number"],
                protocol=facts["protocol"],
            )
            by_uid[facts["uid"]] = info
        info.records.append(record)
    for info in by_uid.values():
        _analyse_series(info)
    series = sorted(by_uid.values(), key=lambda s: (-len(s.records), s.uid))
    return DicomCatalogue(series=series, skipped=dict(skipped), n_files=len(source.refs))


def open_catalogue(path: Path | str) -> tuple[DicomSource, DicomCatalogue]:
    """Opens a folder tree, a zip file, or one file. Returns the open source and its catalogue.

    For one file, the function scans the folder of the file (not recursively). Only the
    series of that file stays in the catalogue. The caller closes the source.
    """
    source = open_source(path)
    try:
        if source.kind != "file":
            return source, catalogue_source(source)
        record, facts, reason = _read_header(source, source.refs[0])
        if record is None or facts is None:
            raise ValueError(f"Not a usable DICOM image file ({reason})")
        siblings = []
        for p in source.root.iterdir():
            if p.is_file() and not p.is_symlink() and not p.name.startswith("."):
                siblings.append(p.name)
                if len(siblings) > MAX_FILES:
                    raise ValueError(f"Too many files next to the input file (limit {MAX_FILES})")
        siblings.sort()
        sib_source = DicomSource("folder", source.root, siblings)
        return sib_source, catalogue_source(sib_source, only_series=facts["uid"])
    except Exception:
        source.close()
        raise


def catalogue(path: Path | str) -> DicomCatalogue:
    """Scans a folder tree, a zip file, or one file and returns the catalogue."""
    source, cat = open_catalogue(path)
    source.close()
    return cat


# ---------------------------------------------------------------------------
# Series choice
# ---------------------------------------------------------------------------


@dataclass
class SeriesChoice:
    """Holds the candidates left after the geometry rules, best first, and the notes about the rules."""

    candidates: list[SeriesInfo]
    notes: list[str] = field(default_factory=list)
    explicit: bool = False


def _mean_perpendicularity(series: SeriesInfo, others: list[SeriesInfo]) -> float | None:
    """Returns the mean |cos| between the normal of a series and the normals of other, non-parallel cine stacks."""
    vals = []
    for o in others:
        if o is series or o.normal is None or series.normal is None:
            continue
        c = abs(float(np.dot(series.normal, o.normal)))
        if c < PARALLEL_COS:
            vals.append(c)
    return float(np.mean(vals)) if vals else None


def geometry_filter(cat: DicomCatalogue, cands: list[SeriesInfo]) -> tuple[list[SeriesInfo], list[str]]:
    """Keeps the candidates whose stack normal fits a short-axis stack.

    (a) Axis prior: |n . apex| >= MIN_AXIS_COS. If no candidate passes, all candidates stay.
        A note then asks for the model check. Examples: right-sided heart, situs inversus, odd prescription.
    (b) Mutual check: the normal of a short-axis stack is perpendicular to the normals
        of the long-axis stacks of the same study. All long-axis stacks contain the long axis.
        They are about 60 degrees apart, so their mean |cos| is higher.
    """
    notes: list[str] = []
    kept = [c for c in cands if c.n_dot_apex is not None and abs(c.n_dot_apex) >= MIN_AXIS_COS]
    if not kept:
        notes.append("axis_prior_failed_model_check_only")
        kept = list(cands)
    if len(kept) > 1:
        others = [s for s in cat.series if s.n_phases >= MIN_PHASES and s.normal is not None]
        scores = {c.uid: _mean_perpendicularity(c, others) for c in kept}
        known = [v for v in scores.values() if v is not None]
        if known:
            best = min(known)
            kept = [c for c in kept if scores[c.uid] is None or scores[c.uid] <= best + PERPENDICULAR_MARGIN]
    kept.sort(key=lambda s: (-s.n_positions, -s.n_phases, s.uid))
    return kept, notes


def choose_series(cat: DicomCatalogue, series: str | None = None) -> SeriesChoice:
    """Chooses the short-axis cine candidates by geometry.

    series is an explicit choice. It is a series label (for example "s-3f9a1c") or a series key.
    Without it, the geometry rules run. The caller then decides among the remaining candidates.
    """
    if series is not None:
        for s in cat.series:
            if series in (s.label, s.uid):
                if not s.is_candidate:
                    raise NoCineSeriesError(
                        f"Series {s.label} is not a short-axis cine candidate: " + ", ".join(s.reject_reasons)
                    )
                return SeriesChoice([s], [], explicit=True)
        raise NoCineSeriesError(f"The requested series was not found.\nSeries found:\n{cat.describe()}")
    cands = cat.candidates()
    if not cands:
        raise NoCineSeriesError(
            "No short-axis cine series found. A candidate needs at least "
            f"{MIN_SLICE_POSITIONS} parallel slice positions and {MIN_PHASES} phases per position.\n"
            f"Series found:\n{cat.describe()}"
        )
    if len({s.study_uid for s in cands}) > 1:
        raise NoCineSeriesError(
            "The input holds candidates from more than one study. Pass one study folder or use --series.\n"
            f"Series found:\n{cat.describe()}"
        )
    kept, notes = geometry_filter(cat, cands)
    return SeriesChoice(kept, notes)


def mirror_needed(n_dot_apex: float | None) -> bool | None:
    """Returns True if the in-plane image needs a mirror to get the usual view from the apex.

    None means the header cannot decide: |n . apex| is below MIN_AXIS_COS.
    A wrong patient position entry (for example feet-first entered as head-first) gives |cos| near 1/3
    and the wrong sign. Thus a weak axis never decides the mirror.
    """
    if n_dot_apex is None or abs(n_dot_apex) < MIN_AXIS_COS:
        return None
    return n_dot_apex > 0


# ---------------------------------------------------------------------------
# Volume building
# ---------------------------------------------------------------------------


def _decode_pixels(source: DicomSource, ref: str) -> np.ndarray:
    pydicom = _require_pydicom()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Only the pixel tags are read, so patient tags are never loaded.
            ds = pydicom.dcmread(source.open(ref), specific_tags=list(PIXEL_TAGS))
    except OSError as exc:  # the message of an OSError holds the path: do not pass it on
        raise VolumeBuildError(f"Cannot read an image file ({type(exc).__name__})") from None
    except Exception as exc:
        raise VolumeBuildError(f"Cannot parse an image file ({type(exc).__name__})") from None
    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception as exc:  # missing decoder for a compressed syntax, damaged data
        raise VolumeBuildError(
            f"Cannot decode pixel data ({type(exc).__name__}). A compressed transfer syntax may need "
            "an extra decoder package."
        ) from exc
    if arr.ndim != 2:
        raise VolumeBuildError("Only single-channel 2D images are supported")
    slope = float(ds.get("RescaleSlope", 1.0) or 1.0)
    intercept = float(ds.get("RescaleIntercept", 0.0) or 0.0)
    return arr * slope + intercept


def build_volume(source: DicomSource, series: SeriesInfo, case_id: str) -> CineVolume:
    """Builds the (i, j, k, t) array of a chosen series."""
    recs = series.records
    positions = [r.position for r in recs]
    clusters = _cluster_positions(positions)
    centers = np.array([np.mean([positions[i] for i in c]) for c in clusters])
    steps = np.diff(centers)
    median_step = float(np.median(steps))
    if median_step <= 0:
        raise VolumeBuildError("Slice positions are not distinct")
    gaps = np.flatnonzero(steps > GAP_FACTOR * median_step)
    if gaps.size:
        raise VolumeBuildError(
            f"Missing slice: gap of {steps[gaps[0]]:.1f} mm between slice positions "
            f"(median step {median_step:.1f} mm)"
        )
    if series.pixel_spacing is None or series.matrix is None:
        raise VolumeBuildError("Mixed pixel spacing or image size in the series")
    rows, cols = series.matrix
    spacing_row, spacing_col = series.pixel_spacing  # row spacing -> j step, column spacing -> i step

    # Orders the phases of every slice: TriggerTime first, InstanceNumber as fallback.
    ordered: list[list[ImageRecord]] = []
    times_by_slice: list[list[float] | None] = []
    for members in clusters:
        group = [recs[i] for i in members]
        times = [g.trigger_time for g in group]
        insts = [g.instance_number for g in group]
        if None not in times and len({round(t, 3) for t in times}) == len(times):  # type: ignore[type-var]
            order = sorted(range(len(group)), key=lambda x: times[x])  # type: ignore[arg-type,return-value]
            times_by_slice.append([float(times[x]) for x in order])  # type: ignore[arg-type]
        elif None not in insts and len(set(insts)) == len(insts):
            order = sorted(range(len(group)), key=lambda x: insts[x])  # type: ignore[arg-type,return-value]
            times_by_slice.append(None)
        else:
            raise VolumeBuildError("Cannot order the phases of a slice (no unique TriggerTime or InstanceNumber)")
        ordered.append([group[x] for x in order])

    warnings: list[str] = []
    summary_extra: dict[str, Any] = {}
    counts = sorted({len(g) for g in ordered})
    n_t = counts[0]
    if len(counts) != 1:
        # Keeps the common number of phases only if the kept TriggerTime points of all slices agree
        # within half a frame interval. Otherwise the phases of the slices do not match: do not guess.
        reason = f"Slices have different numbers of phases ({counts}). Cannot build one volume."
        if any(t is None for t in times_by_slice):
            raise VolumeBuildError(reason + " (no TriggerTime to align the phases)")
        kept = np.array([t[:n_t] for t in times_by_slice])  # type: ignore[index]
        ref = kept[int(np.argmax([len(g) for g in ordered]))]
        interval = float(np.median(np.diff(ref)))
        deviation = float(np.abs(kept - ref).max())
        if interval <= 0 or deviation > 0.5 * interval:
            raise VolumeBuildError(
                reason + f" The TriggerTime points differ by {deviation:.0f} ms (half a frame is {interval / 2:.0f} ms)."
            )
        ordered = [g[:n_t] for g in ordered]
        warnings.append(f"phase_count_truncated({n_t}_of_{counts[-1]}_phases_kept)")
        summary_extra["phase_truncation"] = {"kept": n_t, "counts_found": counts, "max_trigger_deviation_ms": round(deviation, 1)}

    data = np.zeros((cols, rows, len(clusters), n_t), dtype=np.float32)
    inst = np.full((len(clusters), n_t), -1, dtype=np.int64)
    for k, group in enumerate(ordered):
        for t, g in enumerate(group):
            data[:, :, k, t] = _decode_pixels(source, g.ref).T  # (rows, cols) -> (i=col, j=row)
            inst[k, t] = g.instance_number if g.instance_number is not None else -1

    sx, sy, sz = float(spacing_col), float(spacing_row), median_step
    affine = np.diag([-sx, -sy, sz, 1.0])  # same resolved grid as the ACDC placeholder sform
    return CineVolume(
        data=data,
        spacing_mm=(sx, sy, sz),
        affine=affine,
        source_kind="dicom",
        case_id=case_id,
        series_summary={
            **series.summary(),
            "n_dot_apex": series.n_dot_apex,
            "series_label": series.label,
            **summary_extra,
        },
        warnings=warnings,
        instance_numbers=inst,
    )
