"""Preprocesses M&Ms data and loads slices from extra training data sources."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Any, Sequence
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
import torch  # noqa: E402

from cmr.data.preprocess import (  # noqa: E402
    CLIP_PERCENTILES,
    PIPELINE_VERSION,
    TARGET_SIZE,
    TARGET_SPACING_XY,
    _validate_safe_out_dir,
    process_volume,
)
from cmr.paths import resolve_path  # noqa: E402
from cmr.viz.figures import MASK_CMAP  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_):
        return iterable

# M&Ms labels (1=LV, 2=MYO, 3=RV) map to ACDC labels (1=RV, 2=MYO, 3=LV).
MNMS_LABEL_REMAP: dict[int, int] = {0: 0, 1: 3, 2: 2, 3: 1}
_MNMS_REMAP_LUT = np.array([MNMS_LABEL_REMAP[i] for i in range(4)], dtype=np.uint8)
MNMS_DEFAULT_CSV = "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
MNMS_LABELED_SPLITS: tuple[str, ...] = ("Training/Labeled", "Validation", "Testing")
MNMS_UNLABELED_SPLIT = "Training/Unlabeled"
LV_MYO_CONTACT_WARN_THRESHOLD = 0.3

_SLICE_NAME_RE = re.compile(r"^(?P<vol>.+)_slice(?P<idx>\d+)\.pt$")


@dataclass(frozen=True)
class ExtraSourceSpec:
    """Holds the validated configuration for one extra training source."""

    path: Path
    fraction: float = 1.0
    exclude_vendors: tuple[str, ...] = ()
    include_vendors: tuple[str, ...] | None = None
    weight: float = 1.0
    n_cases: int | None = None
    exclude_cases: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadedExtraSource:
    """Holds the selected and stacked slices loaded from one extra training source."""

    images: torch.Tensor
    labels: torch.Tensor
    volumes: list[str]
    filenames: list[str]
    selected_cases: list[str]

    @property
    def n_slices(self) -> int:
        return int(self.images.size(0))


def _sha256_file(path: Path) -> str:
    """Returns SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_phase_index(raw: str | None) -> int | None:
    """Parses a non-negative integer frame index from a CSV cell."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    if re.fullmatch(r"[0-9]+", text):
        return int(text)
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0 or not val.is_integer():
        return None
    return int(val)


def find_mnms_csv(raw_dir: Path) -> Path:
    """Locates the M&Ms metadata CSV in raw_dir."""
    default_csv = raw_dir / MNMS_DEFAULT_CSV
    if default_csv.is_file():
        return default_csv
    csv_files = sorted(p for p in raw_dir.glob("*.csv") if p.is_file())
    if len(csv_files) == 1:
        return csv_files[0]
    for candidate in csv_files:
        if "m&m" in candidate.name.lower() or "mnms" in candidate.name.lower():
            return candidate
    raise FileNotFoundError(f"M&Ms metadata CSV not found in {raw_dir}")


def read_mnms_csv(csv_path: Path | str) -> tuple[dict[str, dict[str, Any]], str]:
    """Reads the M&Ms UTF-8 BOM CSV into a map keyed by External code."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"M&Ms CSV not found: {path}")
    csv_sha = _sha256_file(path)
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"M&Ms CSV has no header: {path}")
        for raw_row in reader:
            cleaned = {
                (k.strip() if k is not None else ""): (v.strip() if isinstance(v, str) else "")
                for k, v in raw_row.items()
            }
            code = cleaned.get("External code", "")
            if not code:
                continue
            vendor = cleaned.get("VendorName") or cleaned.get("Vendor") or ""
            rows[code] = {
                "code": code,
                "vendor": vendor,
                "vendor_code": cleaned.get("Vendor", ""),
                "centre": cleaned.get("Centre", ""),
                "ed": _parse_phase_index(cleaned.get("ED")),
                "es": _parse_phase_index(cleaned.get("ES")),
                "pathology": cleaned.get("Pathology", ""),
            }
    return rows, csv_sha


def remap_mnms_labels(label: np.ndarray) -> np.ndarray:
    """Remaps M&Ms labels {0:0, 1:3, 2:2, 3:1} to match ACDC labels."""
    arr = np.asarray(label)
    if not np.isfinite(arr).all():
        raise ValueError("Label array contains non-finite values")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded):
        raise ValueError("Label array contains non-integer values")
    int_arr = rounded.astype(np.int64)
    if not np.isin(int_arr, (0, 1, 2, 3)).all():
        raise ValueError("Label values must be 0, 1, 2, or 3")
    return _MNMS_REMAP_LUT[int_arr]


def compute_lv_myo_contact_fraction(label_slices: Sequence[np.ndarray]) -> float | None:
    """Returns the fraction of LV boundary pixels that touch myocardium."""
    struct = ndimage.generate_binary_structure(2, 1)
    contact_pixels = 0
    boundary_pixels = 0
    for lab in label_slices:
        lv = lab == 3
        if not np.any(lv):
            continue
        myo = lab == 2
        lv_boundary = lv & ~ndimage.binary_erosion(lv, structure=struct, border_value=0)
        b_count = int(lv_boundary.sum())
        if b_count == 0:
            continue
        myo_dilated = ndimage.binary_dilation(myo, structure=struct)
        contact_pixels += int((lv_boundary & myo_dilated).sum())
        boundary_pixels += b_count
    if boundary_pixels == 0:
        return None
    return float(contact_pixels / boundary_pixels)


def _write_qa_overlays(
    slice_records: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    per_vendor: int = 3,
    max_panels: int = 12,
    seed: int = 42,
) -> Path | None:
    """Plots up to 12 random slices (3 per vendor) with remapped label overlays."""
    if not slice_records:
        return None
    rng = random.Random(seed)
    by_vendor: dict[str, list[dict[str, Any]]] = {}
    for rec in slice_records:
        by_vendor.setdefault(str(rec["vendor"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    for vendor in sorted(by_vendor):
        items = list(by_vendor[vendor])
        fg_items = [r for r in items if r["has_fg"]]
        bg_items = [r for r in items if not r["has_fg"]]
        rng.shuffle(fg_items)
        rng.shuffle(bg_items)
        picked = (fg_items + bg_items)[:per_vendor]
        selected.extend(picked)

    if len(selected) > max_panels:
        rng.shuffle(selected)
        selected = selected[:max_panels]
    if not selected:
        return None

    ncols = min(4, len(selected))
    nrows = math.ceil(len(selected) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.4 * ncols, 3.4 * nrows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")

    for ax, rec in zip(axes.flat, selected):
        sample = torch.load(rec["path"], map_location="cpu", weights_only=True)
        image2d = sample["image"].squeeze(0).numpy()
        mask2d = sample["label"].numpy()
        lo, hi = np.percentile(image2d, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        ax.imshow(image2d, cmap="gray", vmin=lo, vmax=hi)
        ax.imshow(
            np.ma.masked_equal(mask2d, 0),
            cmap=MASK_CMAP,
            vmin=0,
            vmax=3,
            alpha=0.5,
            interpolation="nearest",
        )
        ax.set_title(
            f"{rec['vendor']} | {rec['case']} {rec['phase']} s{rec['slice']:02d}",
            fontsize=8.5,
        )

    fig.suptitle("M&Ms QA overlays (Blue RV / amber MYO / red LV)", fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def preprocess_mnms(
    raw_dir: Path | str,
    out_dir: Path | str,
    *,
    overwrite: bool = False,
    limit_cases: int | None = None,
    target_spacing_xy_mm: float = TARGET_SPACING_XY,
    target_size: int = TARGET_SIZE,
    clip_percentiles: tuple[float, float] | list[float] = CLIP_PERCENTILES,
) -> dict[str, Any]:
    """Preprocesses labeled M&Ms 4D NIfTI volumes into 2D .pt training slices."""
    if limit_cases is not None:
        if isinstance(limit_cases, bool) or not isinstance(limit_cases, int) or limit_cases < 1:
            raise ValueError(f"limit_cases must be an integer >= 1, got {limit_cases!r}")

    clip_pair = (float(clip_percentiles[0]), float(clip_percentiles[1]))
    raw_resolved = Path(raw_dir).resolve()
    out_resolved = Path(out_dir).resolve()
    _validate_safe_out_dir(out_resolved, raw_resolved)

    if not raw_resolved.is_dir():
        raise FileNotFoundError(f"M&Ms raw directory not found: {raw_resolved}")

    csv_path = find_mnms_csv(raw_resolved)
    csv_rows, csv_sha = read_mnms_csv(csv_path)

    if out_resolved.exists() and not overwrite:
        raise FileExistsError(f"{out_resolved} exists. Pass overwrite=True or choose another output path.")

    skipped_cases: list[dict[str, Any]] = []
    unlabeled_dir = raw_resolved / MNMS_UNLABELED_SPLIT
    if unlabeled_dir.is_dir():
        for entry in sorted(unlabeled_dir.iterdir(), key=lambda p: p.name):
            if entry.is_dir() and not entry.name.startswith("."):
                skipped_cases.append(
                    {"case": entry.name, "split": MNMS_UNLABELED_SPLIT, "reason": "unlabeled_split"}
                )

    candidates: list[tuple[str, Path]] = []
    for split_rel in MNMS_LABELED_SPLITS:
        split_dir = raw_resolved / split_rel
        if not split_dir.is_dir():
            continue
        for entry in sorted(split_dir.iterdir(), key=lambda p: p.name):
            if entry.is_dir() and not entry.name.startswith("."):
                candidates.append((split_rel, entry))

    if limit_cases is not None:
        candidates = candidates[:limit_cases]

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_resolved.name}.tmp-", dir=out_resolved.parent))
    backup_dir: Path | None = None
    try:
        train_dest = staging_dir / "train"
        train_dest.mkdir(parents=True, exist_ok=True)

        included_cases: dict[str, dict[str, Any]] = {}
        skipped_phases: list[dict[str, Any]] = []
        slices_per_vendor: dict[str, int] = {}
        slices_per_centre: dict[str, int] = {}
        slice_records: list[dict[str, Any]] = []
        case_contacts: list[float] = []
        total_volumes = 0
        total_slices = 0

        for split_rel, case_dir in tqdm(candidates, desc="mnms"):
            code = case_dir.name
            info = csv_rows.get(code)
            if info is None:
                skipped_cases.append({"case": code, "split": split_rel, "reason": "missing_csv_entry"})
                continue

            img_path = case_dir / f"{code}_sa.nii.gz"
            gt_path = case_dir / f"{code}_sa_gt.nii.gz"
            if not img_path.is_file() or not gt_path.is_file():
                skipped_cases.append({"case": code, "split": split_rel, "reason": "missing_nifti"})
                continue

            img_obj = nib.load(str(img_path))
            gt_obj = nib.load(str(gt_path))
            # Reads arrays as stored without NIfTI reorientation, matching ACDC.
            img_4d = np.asarray(img_obj.dataobj)
            gt_4d = np.asarray(gt_obj.dataobj)
            if img_4d.ndim != 4 or gt_4d.ndim != 4:
                skipped_cases.append({"case": code, "split": split_rel, "reason": "not_4d_volume"})
                continue

            zooms = np.asarray(img_obj.header.get_zooms()[:3], dtype=float)
            if zooms.shape != (3,) or not np.isfinite(zooms).all() or np.any(zooms <= 0):
                skipped_cases.append({"case": code, "split": split_rel, "reason": "invalid_spacing"})
                continue

            vendor = str(info["vendor"])
            centre = str(info["centre"])
            pathology = str(info["pathology"])
            case_phases: list[str] = []
            case_slices = 0
            case_label_slices: list[np.ndarray] = []

            for phase, frame_idx in (("ED", info["ed"]), ("ES", info["es"])):
                if frame_idx is None:
                    skipped_phases.append(
                        {"case": code, "phase": phase, "frame_index": None, "reason": "invalid_phase_index"}
                    )
                    continue
                if (
                    frame_idx < 0
                    or frame_idx >= img_4d.shape[3]
                    or frame_idx >= gt_4d.shape[3]
                ):
                    skipped_phases.append(
                        {
                            "case": code,
                            "phase": phase,
                            "frame_index": int(frame_idx),
                            "reason": "phase_index_out_of_range",
                        }
                    )
                    continue

                img_3d = img_4d[:, :, :, frame_idx]
                gt_3d = gt_4d[:, :, :, frame_idx]
                if img_3d.shape != gt_3d.shape:
                    skipped_phases.append(
                        {
                            "case": code,
                            "phase": phase,
                            "frame_index": int(frame_idx),
                            "reason": "shape_mismatch",
                        }
                    )
                    continue

                if not np.any(gt_3d > 0):
                    skipped_phases.append(
                        {
                            "case": code,
                            "phase": phase,
                            "frame_index": int(frame_idx),
                            "reason": "empty_label",
                        }
                    )
                    continue

                try:
                    remapped_3d = remap_mnms_labels(gt_3d)
                except ValueError:
                    skipped_phases.append(
                        {
                            "case": code,
                            "phase": phase,
                            "frame_index": int(frame_idx),
                            "reason": "invalid_label_values",
                        }
                    )
                    continue

                slices = process_volume(
                    img_3d.astype(np.float32),
                    remapped_3d,
                    zooms,
                    target_xy=float(target_spacing_xy_mm),
                    target_size=int(target_size),
                    clip_percentiles=clip_pair,
                )
                frame_name = f"{code}_frame{phase}"
                case_phases.append(phase)
                total_volumes += 1

                for s, (img_s, lab_s) in enumerate(slices):
                    assert lab_s is not None
                    pt_path = train_dest / f"{frame_name}_slice{s:02d}.pt"
                    item: dict[str, Any] = {
                        "image": torch.from_numpy(img_s).unsqueeze(0),
                        "label": torch.from_numpy(lab_s).long(),
                        "meta": {
                            "patient": code,
                            "frame": frame_name,
                            "slice": s,
                            "n_slices": len(slices),
                            "source": "mnms",
                            "vendor": vendor,
                            "centre": centre,
                            "phase": phase,
                            "pathology": pathology,
                        },
                    }
                    torch.save(item, pt_path)
                    case_slices += 1
                    total_slices += 1
                    case_label_slices.append(lab_s)
                    slice_records.append(
                        {
                            "path": pt_path,
                            "vendor": vendor,
                            "case": code,
                            "phase": phase,
                            "slice": s,
                            "has_fg": bool(np.any(lab_s > 0)),
                        }
                    )

            if case_slices == 0:
                skipped_cases.append({"case": code, "split": split_rel, "reason": "no_valid_phases"})
                continue

            included_cases[code] = {
                "split": split_rel,
                "vendor": vendor,
                "centre": centre,
                "pathology": pathology,
                "phases": case_phases,
                "volumes": len(case_phases),
                "slices": case_slices,
            }
            slices_per_vendor[vendor] = slices_per_vendor.get(vendor, 0) + case_slices
            slices_per_centre[centre] = slices_per_centre.get(centre, 0) + case_slices
            contact = compute_lv_myo_contact_fraction(case_label_slices)
            if contact is not None:
                case_contacts.append(contact)

        mean_contact = float(np.mean(case_contacts)) if case_contacts else None
        if mean_contact is not None and mean_contact < LV_MYO_CONTACT_WARN_THRESHOLD:
            print(
                f"WARNING: Mean LV-to-myocardium contact fraction is {mean_contact:.3f} "
                f"(< {LV_MYO_CONTACT_WARN_THRESHOLD:.1f}). Check the label remap."
            )

        _write_qa_overlays(slice_records, staging_dir / "qa_overlays.png")

        manifest: dict[str, Any] = {
            "source": "mnms",
            "pipeline_version": PIPELINE_VERSION,
            "target_spacing_xy_mm": float(target_spacing_xy_mm),
            "target_size": int(target_size),
            "clip_percentiles": list(clip_pair),
            "csv_file": csv_path.name,
            "csv_sha256": csv_sha,
            "label_remap": {str(k): v for k, v in MNMS_LABEL_REMAP.items()},
            "included_cases": included_cases,
            "skipped_cases": skipped_cases,
            "skipped_phases": skipped_phases,
            "counts": {
                "included_cases": len(included_cases),
                "skipped_cases": len(skipped_cases),
                "skipped_phases": len(skipped_phases),
                "volumes": total_volumes,
                "slices": total_slices,
            },
            "slices_per_vendor": dict(sorted(slices_per_vendor.items())),
            "slices_per_centre": dict(sorted(slices_per_centre.items())),
            "mean_lv_myo_contact": mean_contact,
        }
        (staging_dir / "preprocess_extra_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if out_resolved.exists():
            backup_dir = out_resolved.parent / f".{out_resolved.name}.bak-{uuid.uuid4().hex[:8]}"
            out_resolved.replace(backup_dir)
        staging_dir.replace(out_resolved)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        return manifest
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not out_resolved.exists():
            backup_dir.replace(out_resolved)
        raise


def preprocess_extra_source(
    source: str,
    raw_dir: Path | str,
    out_dir: Path | str,
    *,
    overwrite: bool = False,
    limit_cases: int | None = None,
    target_spacing_xy_mm: float = TARGET_SPACING_XY,
    target_size: int = TARGET_SIZE,
    clip_percentiles: tuple[float, float] | list[float] = CLIP_PERCENTILES,
) -> dict[str, Any]:
    """Dispatches preprocessing for a supported extra source."""
    name = str(source).strip().lower()
    if name == "mnms":
        return preprocess_mnms(
            raw_dir,
            out_dir,
            overwrite=overwrite,
            limit_cases=limit_cases,
            target_spacing_xy_mm=target_spacing_xy_mm,
            target_size=target_size,
            clip_percentiles=clip_percentiles,
        )
    raise ValueError(f"Unsupported extra source: {source!r}")


def parse_extra_sources(raw: Any) -> list[ExtraSourceSpec]:
    """Validates and parse train.extra_sources entries."""
    if raw is None or raw == []:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"train.extra_sources must be a list, got {type(raw).__name__}")

    specs: list[ExtraSourceSpec] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"train.extra_sources[{idx}] must be a mapping")
        raw_path = entry.get("path")
        if not raw_path or not isinstance(raw_path, (str, Path)):
            raise ValueError(f"train.extra_sources[{idx}].path must be a non-empty path")
        resolved = resolve_path(raw_path)

        raw_fraction = entry.get("fraction", 1.0)
        if isinstance(raw_fraction, bool) or not isinstance(raw_fraction, (int, float)):
            raise ValueError(f"train.extra_sources[{idx}].fraction must be a number")
        fraction = float(raw_fraction)
        if not math.isfinite(fraction) or not (0.0 <= fraction <= 1.0):
            raise ValueError(f"train.extra_sources[{idx}].fraction must be in [0, 1], got {fraction}")

        raw_n_cases = entry.get("n_cases")
        n_cases: int | None = None
        if raw_n_cases is not None:
            if isinstance(raw_n_cases, bool) or not isinstance(raw_n_cases, int) or raw_n_cases <= 0:
                raise ValueError(f"train.extra_sources[{idx}].n_cases must be a positive integer")
            if "fraction" in entry:
                raise ValueError(f"train.extra_sources[{idx}]: n_cases and fraction are mutually exclusive")
            n_cases = raw_n_cases

        raw_weight = entry.get("weight", 1.0)
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"train.extra_sources[{idx}].weight must be a number")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"train.extra_sources[{idx}].weight must be > 0, got {weight}")

        raw_exclude = entry.get("exclude_vendors")
        if raw_exclude is None:
            exclude_vendors: tuple[str, ...] = ()
        elif isinstance(raw_exclude, (list, tuple)):
            exclude_vendors = tuple(str(v).strip() for v in raw_exclude if str(v).strip())
        else:
            raise ValueError(f"train.extra_sources[{idx}].exclude_vendors must be a list")

        raw_include = entry.get("include_vendors")
        if raw_include is None:
            include_vendors: tuple[str, ...] | None = None
        elif isinstance(raw_include, (list, tuple)):
            cleaned_inc = tuple(str(v).strip() for v in raw_include if str(v).strip())
            include_vendors = cleaned_inc if cleaned_inc else None
        else:
            raise ValueError(f"train.extra_sources[{idx}].include_vendors must be a list or null")

        specs.append(
            ExtraSourceSpec(
                path=resolved,
                fraction=fraction,
                exclude_vendors=exclude_vendors,
                include_vendors=include_vendors,
                weight=weight,
                n_cases=n_cases,
            )
        )
    return specs


def normalize_extra_sources_config(specs: Sequence[ExtraSourceSpec]) -> list[dict[str, Any]]:
    """Converts validated extra source specs to a canonical JSON-safe list."""
    out: list[dict[str, Any]] = []
    for spec in specs:
        item: dict[str, Any] = {
            "path": str(spec.path),
            "fraction": spec.fraction,
            "exclude_vendors": list(spec.exclude_vendors),
            "weight": spec.weight,
        }
        if spec.include_vendors is not None:
            item["include_vendors"] = list(spec.include_vendors)
        if spec.n_cases is not None:
            item["n_cases"] = spec.n_cases
        out.append(item)
    return out


def compute_extra_manifests_sha256(specs: Sequence[ExtraSourceSpec]) -> str:
    """Returns SHA-256 of each extra source manifest joined by commas."""
    if not specs:
        return ""
    hashes: list[str] = []
    for spec in specs:
        manifest_path = spec.path / "preprocess_extra_manifest.json"
        hashes.append(_sha256_file(manifest_path) if manifest_path.is_file() else "")
    return ",".join(hashes)


def _slice_key(path: Path, meta: dict[str, Any]) -> tuple[tuple[str, str], int]:
    """Returns ((patient, frame), slice_index) for volume grouping."""
    match = _SLICE_NAME_RE.match(path.name)
    vol_from_name = match.group("vol") if match else path.stem
    patient = str(meta.get("patient", ""))
    frame = str(meta.get("frame", vol_from_name))
    if "slice" in meta and meta["slice"] is not None:
        slice_idx = int(meta["slice"])
    elif match:
        slice_idx = int(match.group("idx"))
    else:
        slice_idx = 0
    return (patient, frame), slice_idx


def _stack_slice_context(
    images: list[torch.Tensor],
    slice_keys: list[tuple[tuple[str, str], int]],
    slice_context: int,
) -> torch.Tensor:
    """Stacks single slices or 3-slice neighbor stacks within each (patient, frame)."""
    if slice_context == 1:
        return torch.stack(images)
    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for idx, (vol_key, slice_idx) in enumerate(slice_keys):
        groups.setdefault(vol_key, []).append((slice_idx, idx))
    stacked: list[torch.Tensor | None] = [None] * len(images)
    for members in groups.values():
        members.sort()
        ordered = [idx for _, idx in members]
        last = len(ordered) - 1
        for pos, curr_idx in enumerate(ordered):
            prev_idx = ordered[max(pos - 1, 0)]
            next_idx = ordered[min(pos + 1, last)]
            stacked[curr_idx] = torch.cat(
                [images[prev_idx], images[curr_idx], images[next_idx]],
                dim=0,
            )
    return torch.stack([t for t in stacked if t is not None])


def load_extra_source(
    spec: ExtraSourceSpec,
    *,
    seed: int,
    slice_context: int = 1,
    limit: int | None = None,
) -> LoadedExtraSource:
    """Loads, vendor-filter, and case-subsample slices from one extra source folder."""
    if slice_context not in (1, 3):
        raise ValueError(f"slice_context must be 1 or 3, got {slice_context}")
    train_dir = spec.path / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Extra source train directory not found: {train_dir}")
    pt_files = sorted(p for p in train_dir.iterdir() if p.suffix == ".pt")
    if not pt_files:
        raise FileNotFoundError(f"No .pt slices in {train_dir}")

    manifest_vendors: dict[str, str] = {}
    manifest_path = spec.path / "preprocess_extra_manifest.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for cid, cinfo in (manifest_data.get("included_cases") or {}).items():
                if isinstance(cinfo, dict) and cinfo.get("vendor"):
                    manifest_vendors[str(cid)] = str(cinfo["vendor"]).strip()
        except (OSError, json.JSONDecodeError):
            pass

    exclude_set = {v.lower() for v in spec.exclude_vendors}
    include_set = {v.lower() for v in spec.include_vendors} if spec.include_vendors is not None else None

    excluded_cases = set(spec.exclude_cases)
    by_case: dict[str, list[tuple[Path, torch.Tensor, torch.Tensor, dict[str, Any]]]] = {}
    for path in pt_files:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if "label" not in data:
            raise ValueError(f"{path.name} has no label; training requires labeled slices.")
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        patient = str(meta.get("patient") or path.stem.split("_frame", 1)[0])
        vendor = str(meta.get("vendor") or manifest_vendors.get(patient, "")).strip()
        vendor_key = vendor.lower()
        if include_set is not None and vendor_key not in include_set:
            continue
        if exclude_set and vendor_key in exclude_set:
            continue
        if patient in excluded_cases:
            continue
        by_case.setdefault(patient, []).append(
            (path, data["image"].float(), data["label"].long(), meta)
        )

    case_ids = sorted(by_case)
    if not case_ids or spec.fraction <= 0.0:
        return LoadedExtraSource(
            images=torch.empty((0, slice_context, 0, 0), dtype=torch.float32),
            labels=torch.empty((0, 0, 0), dtype=torch.long),
            volumes=[],
            filenames=[],
            selected_cases=[],
        )

    if spec.n_cases is not None:
        rng = random.Random(seed)
        shuffled = list(case_ids)
        rng.shuffle(shuffled)
        if spec.n_cases > len(shuffled):
            logging.getLogger(__name__).warning(
                "n_cases=%d exceeds the %d available cases in %s; using all", spec.n_cases, len(shuffled), spec.path
            )
        selected_cases = sorted(shuffled[: spec.n_cases])
    elif spec.fraction < 1.0:
        rng = random.Random(seed)
        shuffled = list(case_ids)
        rng.shuffle(shuffled)
        n_keep = min(len(shuffled), max(1, round(len(shuffled) * spec.fraction)))
        selected_cases = sorted(shuffled[:n_keep])
    else:
        selected_cases = case_ids

    selected_items: list[tuple[Path, torch.Tensor, torch.Tensor, dict[str, Any]]] = []
    for cid in selected_cases:
        selected_items.extend(by_case[cid])
    selected_items.sort(key=lambda item: item[0].name)

    if limit is not None:
        selected_items = selected_items[: max(1, int(limit))]

    images = [item[1] for item in selected_items]
    labels = [item[2] for item in selected_items]
    volumes = [str(item[3].get("frame", item[0].name)) for item in selected_items]
    filenames = [item[0].name for item in selected_items]
    slice_keys = [_slice_key(item[0], item[3]) for item in selected_items]

    return LoadedExtraSource(
        images=_stack_slice_context(images, slice_keys, slice_context),
        labels=torch.stack(labels),
        volumes=volumes,
        filenames=filenames,
        selected_cases=selected_cases,
    )
