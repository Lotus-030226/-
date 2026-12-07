"""Reads and writes ACDC data: Info.cfg metadata, NIfTI volumes, spacing, and ED/ES frames."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from cmr.paths import SAFE_NAME_RE

ACDC_CLASSES = ("NOR", "MINF", "DCM", "HCM", "RV")
ACDC_PLACEHOLDER_SFORM = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class PatientMeta:
    """Holds patient metadata from Info.cfg. It excludes Disease Group on purpose."""

    patient_id: str
    ed_frame: int
    es_frame: int
    nb_frame: int
    height_cm: float | None
    weight_kg: float | None


@dataclass(frozen=True)
class NiftiVolume:
    """Holds a loaded 3D NIfTI volume with a resolved physical affine in mm."""

    data: np.ndarray
    affine: np.ndarray
    spacing_mm: tuple[float, float, float]
    header: nib.Nifti1Header
    header_unit: str
    grid_policy: str
    path: Path


def canonical_label(value: str | None) -> str:
    """Normalizes ACDC diagnosis group names (maps ARV to RV)."""
    label = "RV" if value == "ARV" else value
    if label not in ACDC_CLASSES:
        raise ValueError(f"Unknown ACDC group label: {value}")
    return label


def read_info_cfg(path: Path | str) -> dict[str, str]:
    """Parses an ACDC Info.cfg file into a key-value dict."""
    info_path = Path(path)
    if not info_path.is_file():
        raise FileNotFoundError(f"Info.cfg not found: {info_path}")
    result: dict[str, str] = {}
    for line in info_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"Invalid Info.cfg line in {info_path}: {line!r}")
        key, value = (part.strip() for part in line.split(":", 1))
        if key in result:
            raise ValueError(f"Duplicate Info.cfg key {key!r} in {info_path}")
        result[key] = value
    return result


def read_patient_metadata(patient_dir: Path | str) -> PatientMeta:
    """Reads ED/ES frames and body measurements from Info.cfg, excluding Group."""
    pdir = Path(patient_dir)
    info = read_info_cfg(pdir / "Info.cfg")

    parsed_ints: dict[str, int] = {}
    for key in ("ED", "ES", "NbFrame"):
        raw = info.get(key, "")
        if not re.fullmatch(r"[1-9][0-9]*", raw):
            raise ValueError(f"Invalid integer {key} metadata in {pdir / 'Info.cfg'}: {raw!r}")
        parsed_ints[key] = int(raw)

    if parsed_ints["ED"] == parsed_ints["ES"] or max(parsed_ints["ED"], parsed_ints["ES"]) > parsed_ints["NbFrame"]:
        raise ValueError(f"Invalid ED/ES frame pair in {pdir / 'Info.cfg'}")

    parsed_floats: dict[str, float | None] = {}
    for key in ("Height", "Weight"):
        if key in info and info[key] != "":
            val = float(info[key])
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"Invalid {key} metadata in {pdir / 'Info.cfg'}: {val}")
            parsed_floats[key] = val
        else:
            parsed_floats[key] = None

    return PatientMeta(
        patient_id=pdir.name,
        ed_frame=parsed_ints["ED"],
        es_frame=parsed_ints["ES"],
        nb_frame=parsed_ints["NbFrame"],
        height_cm=parsed_floats["Height"],
        weight_kg=parsed_floats["Weight"],
    )


def read_patient_group(patient_dir: Path | str) -> str | None:
    """Reads canonical ACDC disease group from Info.cfg for training targets or evaluation only."""
    info = read_info_cfg(Path(patient_dir) / "Info.cfg")
    raw = info.get("Group")
    if not raw:
        return None
    return canonical_label(raw)


def discover_patients(acdc_dir: Path | str, splits: tuple[str, ...] = ("training", "testing")) -> dict[str, list[Path]]:
    """Discovers sorted anonymized patient directories per split."""
    base = Path(acdc_dir)
    cohorts: dict[str, list[Path]] = {}
    seen: set[str] = set()
    for split in splits:
        split_dir = base / split
        if not split_dir.is_dir():
            cohorts[split] = []
            continue
        patients = sorted(p for p in split_dir.glob("patient*") if p.is_dir())
        for p in patients:
            if p.name in seen:
                raise ValueError(f"Duplicate patient ID across splits: {p.name}")
            seen.add(p.name)
        cohorts[split] = patients
    return cohorts


def find_patient_dir(case_ref: str | Path, acdc_dir: Path | None = None) -> Path:
    """Resolves a case directory path or a safe single-level patient ID."""
    raw = str(case_ref)
    candidate = Path(case_ref)
    if candidate.is_dir():
        return candidate.resolve()
    if acdc_dir is not None:
        if not SAFE_NAME_RE.fullmatch(raw):
            raise ValueError(
                f"Invalid patient ID: {raw!r}. Only letters, digits, '_' and '-' are allowed."
            )
        for split in ("testing", "training"):
            found = Path(acdc_dir) / split / raw
            if found.is_dir():
                return found.resolve()
    raise FileNotFoundError(f"Patient directory not found: {case_ref}")


def get_phase_paths(patient_dir: Path | str, meta: PatientMeta | None = None) -> dict[str, Path | None]:
    """Returns ED/ES image paths and optional GT mask paths for a patient directory."""
    pdir = Path(patient_dir)
    info = meta or read_patient_metadata(pdir)
    pid = info.patient_id
    ed_stem = f"{pid}_frame{info.ed_frame:02d}"
    es_stem = f"{pid}_frame{info.es_frame:02d}"

    ed_mask = pdir / f"{ed_stem}_gt.nii.gz"
    es_mask = pdir / f"{es_stem}_gt.nii.gz"
    return {
        "ed_image": pdir / f"{ed_stem}.nii.gz",
        "es_image": pdir / f"{es_stem}.nii.gz",
        "ed_mask": ed_mask if ed_mask.is_file() else None,
        "es_mask": es_mask if es_mask.is_file() else None,
    }


def resolve_physical_affine(img: nib.Nifti1Image) -> tuple[np.ndarray, tuple[float, float, float], str, str]:
    """Resolves physical mm affine from NIfTI header without modifying disk files.

    Handles the known ACDC placeholder sform diag(-1, -1, 1, 1) with unknown units.
    Applies header.get_zooms()[:3] to match the official ACDC metrics.
    """
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if any(not math.isfinite(z) or z <= 0 for z in zooms):
        raise ValueError(f"Invalid positive 3D voxel zooms: {zooms}")

    header_unit = str(img.header.get_xyzt_units()[0])
    affine = np.asarray(img.affine, dtype=float)
    sform_code = int(img.header["sform_code"])
    qform_code = int(img.header["qform_code"])

    if (
        sform_code == 2
        and qform_code == 0
        and header_unit == "unknown"
        and np.array_equal(affine, ACDC_PLACEHOLDER_SFORM)
    ):
        resolved = np.diag([-zooms[0], -zooms[1], zooms[2], 1.0])
        return resolved, zooms, header_unit, "acdc_placeholder_sform_pixdim"

    if header_unit not in ("mm", "unknown"):
        raise ValueError(f"Unsupported NIfTI spatial unit: {header_unit}")

    policy = "explicit_mm" if header_unit == "mm" else "header_affine_unknown_unit"
    return affine, zooms, header_unit, policy


def load_nifti_volume(path: Path | str, *, is_mask: bool = False) -> NiftiVolume:
    """Loads a 3D NIfTI image or integer label mask with resolved mm affine."""
    nifti_path = Path(path)
    img = nib.load(str(nifti_path))
    raw = np.asarray(img.dataobj)
    if raw.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {raw.shape}: {nifti_path}")

    affine, zooms, header_unit, grid_policy = resolve_physical_affine(img)
    if is_mask:
        if not np.isfinite(raw).all() or not np.isin(raw, [0, 1, 2, 3]).all():
            raise ValueError(f"Mask labels must be integers in {{0, 1, 2, 3}}: {nifti_path}")
        data = raw.astype(np.uint8)
    else:
        data = raw.astype(np.float32)

    return NiftiVolume(
        data=data,
        affine=affine,
        spacing_mm=zooms,
        header=img.header.copy(),
        header_unit=header_unit,
        grid_policy=grid_policy,
        path=nifti_path,
    )


def save_nifti_mask(
    mask: np.ndarray,
    affine: np.ndarray,
    destination: Path | str,
    *,
    reference_header: nib.Nifti1Header | None = None,
) -> Path:
    """Saves a 3D or 4D uint8 segmentation mask with explicit mm sform affine."""
    arr = np.asarray(mask)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D mask array, got shape {arr.shape}")
    if not np.isfinite(arr).all() or not np.isin(arr, [0, 1, 2, 3]).all():
        raise ValueError("Mask labels must be integers in {0, 1, 2, 3}")
    data = arr.astype(np.uint8)

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)

    header = reference_header.copy() if reference_header is not None else nib.Nifti1Header()
    header.set_slope_inter(None, None)
    header.set_data_dtype(np.uint8)
    nii = nib.Nifti1Image(data, np.asarray(affine, dtype=float), header)
    nii.set_qform(None, code=0)
    nii.set_sform(np.asarray(affine, dtype=float), code=2)
    nii.header.set_xyzt_units("mm")
    nib.save(nii, str(dest))
    return dest
