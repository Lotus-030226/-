"""Preprocesses ACDC data for the 2D U-Net.

Steps: in-plane 1.25 mm cubic resampling, 0.5-99.5 percentile clipping, volume Z-score,
and center crop or pad to 256x256. Slice spacing stays native.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import tempfile
import uuid

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from cmr.paths import PROJECT_ROOT

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in dependencies
    def tqdm(iterable, **_):
        return iterable

PIPELINE_VERSION = "acdc_2d_v2_inplane125_clip_zscore_centercrop256"
TARGET_SPACING_XY = 1.25  # mm
TARGET_SIZE = 256
CLIP_PERCENTILES = (0.5, 99.5)
LABELS = (0, 1, 2, 3)


def read_groups(training_dir: Path | str) -> dict[str, str]:
    """Maps patient ID to disease group from Info.cfg."""
    base = Path(training_dir)
    groups: dict[str, str] = {}
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        cfg = entry / "Info.cfg"
        if not entry.name.startswith("patient") or not cfg.is_file():
            continue
        info = dict(
            line.strip().split(":", 1)
            for line in cfg.read_text(encoding="utf-8").splitlines()
            if ":" in line
        )
        groups[entry.name] = info["Group"].strip()
    return groups


def split_patients(
    groups: dict[str, str],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Splits patients into train and val sets, stratified by group."""
    rng = random.Random(seed)
    train: list[str] = []
    val: list[str] = []
    for group in sorted(set(groups.values())):
        members = sorted(p for p, g in groups.items() if g == group)
        rng.shuffle(members)
        n_val = max(1, round(len(members) * val_fraction))
        val += members[:n_val]
        train += members[n_val:]
    if set(train) & set(val):
        raise ValueError("Train and val patients overlap")
    return sorted(train), sorted(val)


def resample_in_plane(
    image: np.ndarray,
    label: np.ndarray | None,
    spacing: np.ndarray | tuple[float, float, float],
    target_xy: float = TARGET_SPACING_XY,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resamples x and y axes only. The image uses order=3. The label uses order=0."""
    spacing_arr = np.asarray(spacing, dtype=float)
    factors = np.array([spacing_arr[0] / target_xy, spacing_arr[1] / target_xy, 1.0])
    new_shape = np.maximum(np.round(np.array(image.shape) * factors), 1)
    factors = new_shape / np.array(image.shape)
    image = ndimage.zoom(image, factors, order=3)
    if label is not None:
        label = ndimage.zoom(label, factors, order=0)
    return image, label


def normalize_intensity(
    volume: np.ndarray,
    clip_percentiles: tuple[float, float] = CLIP_PERCENTILES,
) -> np.ndarray:
    """Clips to robust percentiles, then applies volume-level Z-score."""
    lo, hi = np.percentile(volume, clip_percentiles)
    volume = np.clip(volume, lo, hi)
    return (volume - volume.mean()) / (volume.std() + 1e-8)


def center_crop_or_pad(
    plane: np.ndarray,
    size: int = TARGET_SIZE,
    pad_value: float | int = 0,
) -> np.ndarray:
    """Crops or pad a 2D array around its center to (size, size)."""
    out = np.full((size, size), pad_value, dtype=plane.dtype)
    h, w = plane.shape
    src_y, src_x = max((h - size) // 2, 0), max((w - size) // 2, 0)
    dst_y, dst_x = max((size - h) // 2, 0), max((size - w) // 2, 0)
    ch, cw = min(h, size), min(w, size)
    out[dst_y : dst_y + ch, dst_x : dst_x + cw] = plane[src_y : src_y + ch, src_x : src_x + cw]
    return out


def process_volume(
    image: np.ndarray,
    label: np.ndarray | None,
    spacing: np.ndarray | tuple[float, float, float],
    *,
    target_xy: float = TARGET_SPACING_XY,
    target_size: int = TARGET_SIZE,
    clip_percentiles: tuple[float, float] = CLIP_PERCENTILES,
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Returns a list of (image_slice, label_slice or None) at target_size, target_xy mm."""
    image, label = resample_in_plane(image.astype(np.float32), label, spacing, target_xy=target_xy)
    image = normalize_intensity(image, clip_percentiles=clip_percentiles).astype(np.float32)
    background = float(image.min())
    if label is not None and not np.isin(label, LABELS).all():
        raise ValueError("Label values must be 0, 1, 2 or 3")
    slices: list[tuple[np.ndarray, np.ndarray | None]] = []
    for s in range(image.shape[2]):
        img = center_crop_or_pad(image[:, :, s], size=target_size, pad_value=background)
        lab = None if label is None else center_crop_or_pad(label[:, :, s].astype(np.uint8), size=target_size)
        slices.append((img, lab))
    return slices


def process_group(
    patients: list[str],
    base_dir: Path | str,
    out_dir: Path | str,
    *,
    target_xy: float = TARGET_SPACING_XY,
    target_size: int = TARGET_SIZE,
    clip_percentiles: tuple[float, float] = CLIP_PERCENTILES,
) -> tuple[int, int]:
    """Preprocesses all frames for a list of patients and writes .pt slice files."""
    base = Path(base_dir)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    volumes = 0
    count = 0
    for pid in tqdm(patients, desc=dest.name):
        frames = sorted(
            f for f in (base / pid).glob(f"{pid}_frame*.nii.gz") if not f.name.endswith("_gt.nii.gz")
        )
        for path in frames:
            frame = path.name.replace(".nii.gz", "")
            gt_path = path.with_name(f"{frame}_gt.nii.gz")
            obj = nib.load(str(path))
            spacing = np.array(obj.header.get_zooms())[:3]
            label = (
                np.asarray(nib.load(str(gt_path)).dataobj).astype(np.uint8)
                if gt_path.is_file()
                else None
            )
            slices = process_volume(
                np.asarray(obj.dataobj, dtype=np.float32),
                label,
                spacing,
                target_xy=target_xy,
                target_size=target_size,
                clip_percentiles=clip_percentiles,
            )
            volumes += 1
            for s, (img, lab) in enumerate(slices):
                item: dict[str, object] = {
                    "image": torch.from_numpy(img).unsqueeze(0),
                    "meta": {"patient": pid, "frame": frame, "slice": s, "n_slices": len(slices)},
                }
                if lab is not None:
                    item["label"] = torch.from_numpy(lab).long()
                torch.save(item, dest / f"{frame}_slice{s:02d}.pt")
                count += 1
    return volumes, count


def _validate_safe_out_dir(out_resolved: Path, acdc_resolved: Path) -> None:
    """Refuses an output directory that equals or contains project root or acdc_dir."""
    project_root = PROJECT_ROOT.resolve()
    if project_root.is_relative_to(out_resolved):
        raise ValueError(
            f"Refusing unsafe out_dir that equals or contains project root: {out_resolved}"
        )
    if acdc_resolved.is_relative_to(out_resolved):
        raise ValueError(
            f"Refusing unsafe out_dir that equals or contains acdc_dir: {out_resolved}"
        )


def preprocess_acdc(
    acdc_dir: Path | str,
    out_dir: Path | str,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
    overwrite: bool = False,
    target_spacing_xy_mm: float = TARGET_SPACING_XY,
    target_size: int = TARGET_SIZE,
    clip_percentiles: tuple[float, float] | list[float] = CLIP_PERCENTILES,
) -> dict[str, object]:
    """Runs the preprocessing on ACDC training and testing folders atomically."""
    if (
        isinstance(val_fraction, bool)
        or not isinstance(val_fraction, (int, float))
        or not (0.0 < float(val_fraction) < 1.0)
    ):
        raise ValueError(f"val_fraction must satisfy 0 < val_fraction < 1, got {val_fraction!r}")

    clip_pair = (float(clip_percentiles[0]), float(clip_percentiles[1]))
    acdc_resolved = Path(acdc_dir).resolve()
    out_resolved = Path(out_dir).resolve()
    _validate_safe_out_dir(out_resolved, acdc_resolved)

    train_dir = acdc_resolved / "training"
    test_dir = acdc_resolved / "testing"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"ACDC training directory not found: {train_dir}")

    groups = read_groups(train_dir)
    if not groups:
        raise ValueError(f"No patients with Info.cfg found in {train_dir}")

    train_pids, val_pids = split_patients(groups, val_fraction=float(val_fraction), seed=seed)
    test_pids = (
        sorted(p.name for p in test_dir.iterdir() if p.name.startswith("patient") and p.is_dir())
        if test_dir.is_dir()
        else []
    )
    if set(test_pids) & (set(train_pids) | set(val_pids)):
        raise ValueError("Test patients overlap with train or val")

    if out_resolved.exists() and not overwrite:
        raise FileExistsError(f"{out_resolved} exists. Pass overwrite=True or choose another output path.")

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_resolved.name}.tmp-", dir=out_resolved.parent))
    backup_dir: Path | None = None
    try:
        print(f"train {len(train_pids)} | val {len(val_pids)} | test {len(test_pids)} patients")
        stats: dict[str, tuple[int, int]] = {}
        for name, pids, base in (
            ("train", train_pids, train_dir),
            ("val", val_pids, train_dir),
            ("test", test_pids, test_dir),
        ):
            stats[name] = process_group(
                pids,
                base,
                staging_dir / name,
                target_xy=float(target_spacing_xy_mm),
                target_size=int(target_size),
                clip_percentiles=clip_pair,
            )
            print(f"{name}: {stats[name][0]} volumes, {stats[name][1]} slices")

        record: dict[str, object] = {
            "version": PIPELINE_VERSION,
            "seed": seed,
            "val_fraction": float(val_fraction),
            "target_spacing_xy_mm": float(target_spacing_xy_mm),
            "target_size": int(target_size),
            "clip_percentiles": list(clip_pair),
            "patients": {"train": train_pids, "val": val_pids, "test": test_pids},
            "groups": groups,
            "counts": {k: {"volumes": v[0], "slices": v[1]} for k, v in stats.items()},
        }
        (staging_dir / "preprocess_split.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if out_resolved.exists():
            backup_dir = out_resolved.parent / f".{out_resolved.name}.bak-{uuid.uuid4().hex[:8]}"
            out_resolved.replace(backup_dir)
        staging_dir.replace(out_resolved)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        return record
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not out_resolved.exists():
            backup_dir.replace(out_resolved)
        raise
