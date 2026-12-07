"""Provides one entry point for cine input: load_cine(path) reads DICOM files, folders, zip files, and NIfTI."""
from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np

from cmr.data import dicom_io
from cmr.deid.tokens import DEFAULT_PRIVATE_RELDIR, SALT_FILENAME, TokenStore
from cmr.data.acdc import resolve_physical_affine
from cmr.data.dicom_io import CineVolume, NoCineSeriesError
from cmr.data.phase_select import series_model_check
from cmr.paths import PROJECT_ROOT, SAFE_NAME_RE
from cmr.seg.infer import UNetPredictor

NIFTI_SUFFIXES = (".nii", ".nii.gz")


def is_nifti_path(path: Path | str) -> bool:
    return str(path).lower().endswith(NIFTI_SUFFIXES)


def _case_token_store() -> TokenStore:
    """Returns the HMAC token store of the de-identification tools (one scheme, one private salt).

    The private folder is data/intake/_private, or the folder in CMR_CASE_ID_PRIVATE_DIR.
    An existing salt file that is empty or too short is an error. An empty salt makes the ids guessable.
    """
    env = os.environ.get("CMR_CASE_ID_PRIVATE_DIR", "").strip()
    private_dir = Path(env) if env else None
    store_dir = (private_dir or (PROJECT_ROOT / DEFAULT_PRIVATE_RELDIR)).resolve()
    salt_file = store_dir / SALT_FILENAME
    if salt_file.is_file() and len(salt_file.read_text(encoding="utf-8").strip()) < 32:
        raise ValueError("The private salt file is empty or too short. Delete it or fix it before use.")
    store = TokenStore(private_dir)
    if not salt_file.is_file():
        store.save()
    return store


def default_case_id(path: Path | str, *, dicom: bool = False) -> str:
    """Returns the case id for the outputs.

    DICOM input: always a salted hash of the resolved path. A folder or file name can hold a person name.
    NIfTI input: the file name if it is a short safe name, else the same hash.
    """
    p = Path(path).resolve()
    name = p.name
    for suffix in (".nii.gz", ".nii", ".zip", ".dcm", ".ima"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    if not dicom and name and len(name) <= 40 and SAFE_NAME_RE.fullmatch(name):
        return name
    return "case-" + _case_token_store().digest(str(p), domain="case")[:8]


def load_nifti_cine(path: Path | str, case_id: str | None = None) -> CineVolume:
    """Loads a 3D or 4D NIfTI file as (i, j, k, t). It does not reorient with the header."""
    p = Path(path)
    img = nib.load(str(p))
    raw = np.asarray(img.dataobj)
    if raw.ndim not in (3, 4):
        raise ValueError(f"Expected a 3D or 4D NIfTI volume, got shape {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("NIfTI volume holds non-finite values")
    affine, zooms, _unit, policy = resolve_physical_affine(img)
    data = raw.astype(np.float32)
    if data.ndim == 3:
        data = data[..., None]
    warnings: list[str] = []
    if data.shape[3] == 1:
        warnings.append("single_phase_input")
    return CineVolume(
        data=data,
        spacing_mm=(float(zooms[0]), float(zooms[1]), float(zooms[2])),
        affine=np.asarray(affine, dtype=float),
        source_kind="nifti",
        case_id=case_id or default_case_id(p),
        series_summary={"grid_policy": policy, "n_phases": int(data.shape[3]), "n_slices": int(data.shape[2])},
        warnings=warnings,
    )


def _description_hint(series: dicom_io.SeriesInfo) -> bool:
    """Checks a weak hint only: the text names a short-axis cine. The code never uses it alone."""
    text = f"{series.description} {series.protocol}".upper()
    banned = ("PERF", "LGE", "T1", "T2", "MAP", "LAX", "LONG", "FLOW")
    return ("SAX" in text or "SHORT" in text) and not any(b in text for b in banned)


def load_cine(
    path: Path | str,
    *,
    series: str | None = None,
    predictor: UNetPredictor | None = None,
    case_id: str | None = None,
) -> CineVolume:
    """Loads a cine volume from a NIfTI file, a DICOM file, a DICOM folder, or a zip of DICOM.

    DICOM series choice, in this order:
    (a) The stack normal must fit a short-axis stack (axis prior from the header).
    (b) The normal must be roughly perpendicular to the other cine stacks of the study.
    (c) The model check on all slices (LV roundness) runs when a predictor is given.
    (d) The series description serves only as a weak tie-break.
    (e) If two or more candidates remain, the function raises an error that asks for --series.
    """
    if is_nifti_path(path):
        if series is not None:
            raise ValueError("--series applies to DICOM input only")
        return load_nifti_cine(path, case_id)

    cid = case_id or default_case_id(path, dicom=True)
    source, cat = dicom_io.open_catalogue(path)
    try:
        choice = dicom_io.choose_series(cat, series)
        vol = _build_choice(source, cat, choice, cid, predictor)
        vol.warnings.extend(choice.notes)
        return vol
    finally:
        source.close()


def _build_choice(
    source: dicom_io.DicomSource,
    cat: dicom_io.DicomCatalogue,
    choice: dicom_io.SeriesChoice,
    cid: str,
    predictor: UNetPredictor | None,
) -> CineVolume:
    cands = choice.candidates
    if choice.explicit or len(cands) == 1:
        vol = dicom_io.build_volume(source, cands[0], cid)
        vol.series_summary["n_other_candidates"] = 0
        return vol

    built: dict[str, CineVolume] = {}
    survivors = list(cands)
    notes: list[str] = []
    check_log: list[str] = []
    if predictor is not None:
        survivors = []
        for s in cands:
            try:
                built[s.uid] = dicom_io.build_volume(source, s, cid)
            except dicom_io.VolumeBuildError as exc:
                check_log.append(f"{s.label}: {exc}")
                continue
            chk = series_model_check(
                predictor, built[s.uid].data, built[s.uid].spacing_mm, dicom_io.mirror_needed(s.n_dot_apex)
            )
            if chk.ok:
                survivors.append(s)
            else:
                check_log.append(f"{s.label}: model check failed ({chk.reason})")
        if not survivors:
            raise NoCineSeriesError(
                "No candidate series looks like a short-axis heart on all slices.\n"
                + "\n".join(check_log)
                + f"\nSeries found:\n{cat.describe()}"
            )
    else:
        notes.append("series_not_checked_by_model")
    if len(survivors) > 1:
        hinted = [s for s in survivors if _description_hint(s)]
        if len(hinted) == 1:
            survivors = hinted
            notes.append("series_chosen_with_description_hint")
    if len(survivors) > 1:
        raise NoCineSeriesError(
            f"{len(survivors)} candidate series remain after the geometry and model checks "
            f"({', '.join(s.label for s in survivors)}). Choose one with --series <label>.\n"
            f"Series found:\n{cat.describe()}"
        )
    best = survivors[0]
    vol = built.get(best.uid) or dicom_io.build_volume(source, best, cid)
    vol.series_summary["n_other_candidates"] = len(cands) - 1
    vol.series_summary["series_check"] = "model" if predictor is not None else "none"
    vol.warnings.extend(notes)
    return vol
