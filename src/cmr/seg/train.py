"""2D U-Net training loop with MPS/CUDA AMP, TensorBoard, and best-Dice checkpointing."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import yaml

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_):
        return iterable

from cmr.data.extra_sources import (
    ExtraSourceSpec,
    compute_extra_manifests_sha256,
    load_extra_source,
    normalize_extra_sources_config,
    parse_extra_sources,
)
from cmr.data.preprocess import PIPELINE_VERSION
from cmr.paths import PROJECT_ROOT, tracking_root, validate_safe_name
from cmr.seg.metrics import CLASS_NAMES, FOREGROUND, confusion_matrix, summarize
from cmr.seg.model import build_model, load_checkpoint, unwrap_model
from cmr.tracking import SafeTracker, collect_environment_tags, run_seed_group
from cmr.utils.device import (
    DeviceConfig,
    autocast,
    clear_cache,
    dataloader_kwargs,
    get_device_config,
    maybe_compile,
)
from cmr.viz.figures import plot_training_curves

HISTORY_FIELDS = (
    [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "train_dice",
        "val_dice",
        "train_miou",
        "val_miou",
        "train_pa",
        "val_pa",
    ]
    + [f"val_dice_{CLASS_NAMES[c]}" for c in FOREGROUND]
    + [f"val_iou_{CLASS_NAMES[c]}" for c in FOREGROUND]
    + [
        "epoch_seconds",
        "data_wait_seconds",
        "compute_seconds",
        "slices_per_second",
        "peak_memory_mb",
    ]
)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_SLICE_NAME_RE = re.compile(r"^(?P<vol>.+)_slice(?P<idx>\d+)\.pt$")


def _slice_volume_key(path: Path, meta: dict[str, Any]) -> tuple[tuple[str, str], int]:
    """Returns ((patient, frame), slice_index) for grouping slices in one volume."""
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


class DiceCELoss(nn.Module):
    """Cross-entropy plus soft Dice or Tversky loss over foreground classes."""

    def __init__(
        self,
        num_classes: int = 4,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        eps: float = 1e-5,
        *,
        dice_mode: str = "batch",
        ce_mode: str = "standard",
        topk_frac: float = 0.2,
        focal_gamma: float = 2.0,
        tversky_beta: float = 0.5,
        class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        dice_mode_norm = str(dice_mode).lower()
        ce_mode_norm = str(ce_mode).lower()
        if dice_mode_norm not in ("batch", "sample", "hybrid"):
            raise ValueError(f"dice_mode must be 'batch', 'sample', or 'hybrid', got {dice_mode!r}")
        if ce_mode_norm not in ("standard", "topk", "focal"):
            raise ValueError(f"ce_mode must be 'standard', 'topk', or 'focal', got {ce_mode!r}")
        if not (0.0 < float(topk_frac) <= 1.0):
            raise ValueError(f"topk_frac must be in (0, 1], got {topk_frac!r}")
        if float(focal_gamma) < 0.0:
            raise ValueError(f"focal_gamma must be >= 0, got {focal_gamma!r}")
        if not (0.0 <= float(tversky_beta) <= 1.0):
            raise ValueError(f"tversky_beta must be in [0, 1], got {tversky_beta!r}")

        weight_tensor: torch.Tensor | None = None
        if class_weights is not None:
            weights = [float(w) for w in class_weights]
            if len(weights) != num_classes:
                raise ValueError(f"class_weights must have length {num_classes}, got {len(weights)}")
            if any(not math.isfinite(w) or w < 0.0 for w in weights):
                raise ValueError("class_weights must be finite and non-negative")
            if num_classes > 1 and sum(weights[1:]) <= 0.0:
                raise ValueError("Foreground class_weights must sum to a positive value")
            weight_tensor = torch.tensor(weights, dtype=torch.float32)

        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.eps = eps
        self.dice_mode = dice_mode_norm
        self.ce_mode = ce_mode_norm
        self.topk_frac = float(topk_frac)
        self.focal_gamma = float(focal_gamma)
        self.tversky_beta = float(tversky_beta)
        self.register_buffer("class_weights", weight_tensor)

    def _ce_loss(
        self,
        logits_f: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.ce_mode == "standard":
            return F.cross_entropy(logits_f, targets, weight=weight)
        if self.ce_mode == "topk":
            pixel_ce = F.cross_entropy(logits_f, targets, weight=weight, reduction="none")
            flat = pixel_ce.reshape(-1)
            k = max(1, min(flat.numel(), int(math.ceil(flat.numel() * self.topk_frac))))
            return torch.topk(flat, k=k, largest=True, sorted=False).values.mean()
        # Focal cross-entropy uses unweighted p_t before optional class weighting.
        unweighted_ce = F.cross_entropy(logits_f, targets, reduction="none")
        pt = torch.exp(-unweighted_ce)
        focal = (1.0 - pt).pow(self.focal_gamma) * unweighted_ce
        if weight is not None:
            pixel_weight = weight[targets]
            return (focal * pixel_weight).sum() / pixel_weight.sum().clamp_min(self.eps)
        return focal.mean()

    def _region_score(
        self,
        probs: torch.Tensor,
        onehot: torch.Tensor,
        dims: tuple[int, ...],
    ) -> torch.Tensor:
        tp = (probs * onehot).sum(dim=dims)
        if self.tversky_beta == 0.5:
            total = probs.sum(dim=dims) + onehot.sum(dim=dims)
            return (2.0 * tp + self.eps) / (total + self.eps)
        alpha = 1.0 - self.tversky_beta
        fp = (probs * (1.0 - onehot)).sum(dim=dims)
        fn = ((1.0 - probs) * onehot).sum(dim=dims)
        return (tp + self.eps) / (tp + alpha * fp + self.tversky_beta * fn + self.eps)

    def _batch_dice_loss(
        self,
        probs: torch.Tensor,
        onehot: torch.Tensor,
        fg_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        score = self._region_score(probs, onehot, dims=(0, 2, 3))
        if fg_weights is None:
            return 1.0 - score.mean()
        return 1.0 - (score * fg_weights).sum() / fg_weights.sum().clamp_min(self.eps)

    def _sample_dice_loss(
        self,
        probs: torch.Tensor,
        onehot: torch.Tensor,
        fg_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        score = self._region_score(probs, onehot, dims=(2, 3))
        present = onehot.sum(dim=(2, 3)) > 0
        if not present.any():
            return score.sum() * 0.0
        if fg_weights is None:
            return 1.0 - score[present].mean()
        pair_weights = fg_weights.unsqueeze(0).expand_as(score) * present.to(score.dtype)
        denom = pair_weights.sum()
        if float(denom.item()) <= 0.0:
            return score.sum() * 0.0
        return 1.0 - (score * pair_weights).sum() / denom

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        weight = (
            None
            if self.class_weights is None
            else self.class_weights.to(device=logits_f.device, dtype=logits_f.dtype)
        )
        ce = self._ce_loss(logits_f, targets, weight)
        probs = F.softmax(logits_f, dim=1)[:, 1:]
        onehot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2)[:, 1:].float()
        fg_weights = None if weight is None else weight[1:]
        if self.dice_mode == "batch":
            dice_loss = self._batch_dice_loss(probs, onehot, fg_weights)
        elif self.dice_mode == "sample":
            dice_loss = self._sample_dice_loss(probs, onehot, fg_weights)
        else:
            dice_loss = 0.5 * self._batch_dice_loss(probs, onehot, fg_weights) + 0.5 * self._sample_dice_loss(
                probs, onehot, fg_weights
            )
        return self.ce_weight * ce + self.dice_weight * dice_loss


class ACDCDataset(Dataset):
    """Preprocessed 2D ACDC slice dataset loaded into host memory."""

    def __init__(
        self,
        pt_folder: Path | str,
        *,
        limit: int | None = None,
        slice_context: int = 1,
    ) -> None:
        if slice_context not in (1, 3):
            raise ValueError(f"slice_context must be 1 or 3, got {slice_context}")
        self.slice_context = int(slice_context)
        folder = Path(pt_folder)
        files = sorted(p for p in folder.iterdir() if p.suffix == ".pt")
        if not files:
            raise FileNotFoundError(f"No .pt slices in {folder}")
        if limit is not None:
            files = files[: max(1, int(limit))]
        images: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        self.volumes: list[str] = []
        self.filenames: list[str] = [p.name for p in files]
        slice_keys: list[tuple[tuple[str, str], int]] = []
        for path in files:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if "label" not in data:
                raise ValueError(f"{path.name} has no label; training requires labeled slices.")
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            images.append(data["image"].float())
            labels.append(data["label"].long())
            self.volumes.append(meta.get("frame", path.name))
            slice_keys.append(_slice_volume_key(path, meta))

        if self.slice_context == 1:
            self.images = torch.stack(images)
        else:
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
            self.images = torch.stack([t for t in stacked if t is not None])
        self.labels = torch.stack(labels)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


class CombinedSliceDataset(Dataset):
    """In-memory union of ACDC and extra-source 2D training slices."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        volumes: list[str],
        filenames: list[str],
    ) -> None:
        self.images = images
        self.labels = labels
        self.volumes = volumes
        self.filenames = filenames

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def build_train_dataset(
    data_dir: Path | str,
    extra_sources: Sequence[ExtraSourceSpec],
    *,
    seed: int,
    limit: int | None = None,
    slice_context: int = 1,
    case_log: list[list[str]] | None = None,
) -> tuple[ACDCDataset | CombinedSliceDataset, torch.Tensor | None, int]:
    """Builds the training dataset from ACDC train plus optional extra sources."""
    acdc_set = ACDCDataset(Path(data_dir) / "train", limit=limit, slice_context=slice_context)
    if not extra_sources:
        return acdc_set, None, 0

    image_parts: list[torch.Tensor] = [acdc_set.images]
    label_parts: list[torch.Tensor] = [acdc_set.labels]
    volumes: list[str] = list(acdc_set.volumes)
    filenames: list[str] = list(acdc_set.filenames)
    weight_parts: list[torch.Tensor] = [torch.ones(len(acdc_set), dtype=torch.double)]
    has_non_unit_weight = False
    extra_slice_count = 0

    for spec in extra_sources:
        loaded = load_extra_source(
            spec,
            seed=seed,
            slice_context=slice_context,
            limit=limit,
        )
        if case_log is not None:
            case_log.append(list(loaded.selected_cases))
        if loaded.n_slices == 0:
            continue
        image_parts.append(loaded.images)
        label_parts.append(loaded.labels)
        volumes.extend(loaded.volumes)
        filenames.extend(loaded.filenames)
        weight_parts.append(torch.full((loaded.n_slices,), float(spec.weight), dtype=torch.double))
        extra_slice_count += loaded.n_slices
        if not math.isclose(spec.weight, 1.0, rel_tol=0.0, abs_tol=1e-12):
            has_non_unit_weight = True

    if extra_slice_count == 0:
        return acdc_set, None, 0

    combined = CombinedSliceDataset(
        torch.cat(image_parts, dim=0),
        torch.cat(label_parts, dim=0),
        volumes,
        filenames,
    )
    source_weights = torch.cat(weight_parts, dim=0) if has_non_unit_weight else None
    return combined, source_weights, extra_slice_count


def build_train_loader(
    train_set: ACDCDataset | CombinedSliceDataset,
    *,
    batch_size: int,
    shuffle_gen: torch.Generator,
    dl_kwargs: dict[str, Any],
    oversample_small: bool = False,
    num_classes: int = 4,
    source_weights: torch.Tensor | None = None,
) -> DataLoader:
    """Builds the training DataLoader with optional per-slice sampling weights."""
    if oversample_small or source_weights is not None:
        if oversample_small:
            sample_weights = compute_oversample_weights(
                train_set.labels,
                num_classes=num_classes,
            )
            if source_weights is not None:
                sample_weights = sample_weights * source_weights
        else:
            assert source_weights is not None
            sample_weights = source_weights
        train_sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(train_set),
            replacement=True,
            generator=shuffle_gen,
        )
        return DataLoader(
            train_set,
            batch_size=batch_size,
            sampler=train_sampler,
            drop_last=len(train_set) >= batch_size,
            **dl_kwargs,
        )
    return DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_set) >= batch_size,
        generator=shuffle_gen,
        **dl_kwargs,
    )


def compute_oversample_weights(
    labels: torch.Tensor,
    *,
    num_classes: int = 4,
    min_pixels: int = 150,
    small_weight: float = 2.0,
) -> torch.Tensor:
    """Computes per-slice sampling weights from training labels only."""
    weights = torch.ones(labels.size(0), dtype=torch.double)
    flat = labels.reshape(labels.size(0), -1)
    small_mask = torch.zeros(labels.size(0), dtype=torch.bool)
    for cls in range(1, num_classes):
        counts = (flat == cls).sum(dim=1)
        small_mask |= (counts > 0) & (counts < min_pixels)
    weights[small_mask] = float(small_weight)
    return weights


def apply_intensity_aug(
    images: torch.Tensor,
    *,
    prob: float = 0.3,
    scale_range: tuple[float, float] = (0.8, 1.2),
    shift_range: tuple[float, float] = (-0.1, 0.1),
    gamma_range: tuple[float, float] = (0.7, 1.5),
) -> torch.Tensor:
    """Applies random scale, shift, and gamma jitter per sample without flips."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    n = images.size(0)
    device = images.device
    apply_mask = torch.rand(n, device=device) < prob
    if not apply_mask.any():
        return images
    scale = torch.empty(n, device=device, dtype=images.dtype).uniform_(*scale_range).view(n, 1, 1, 1)
    shift = torch.empty(n, device=device, dtype=images.dtype).uniform_(*shift_range).view(n, 1, 1, 1)
    shifted = images * scale + shift

    # Normalizes each sample to [0, 1], applies gamma, and restores its min and max.
    x_min = shifted.amin(dim=(1, 2, 3), keepdim=True)
    x_max = shifted.amax(dim=(1, 2, 3), keepdim=True)
    span = x_max - x_min
    has_span = span > 1e-8
    safe_span = torch.where(has_span, span, torch.ones_like(span))
    norm = ((shifted - x_min) / safe_span).clamp(0.0, 1.0)
    gamma = torch.empty(n, device=device, dtype=images.dtype).uniform_(*gamma_range).view(n, 1, 1, 1)
    gamma_img = torch.where(has_span, norm.pow(gamma) * span + x_min, shifted)
    return torch.where(apply_mask.view(n, 1, 1, 1), gamma_img, images)


def augment_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    rotate_deg: float,
    scale_range: tuple[float, float],
    prob: float,
    translate_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies random rotation, scale, and optional shift per sample without flips."""
    if translate_frac < 0.0:
        raise ValueError(f"translate_frac must be >= 0, got {translate_frac}")
    n = images.size(0)
    device = images.device
    apply_mask = (torch.rand(n, device=device) < prob).float()
    angle = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(rotate_deg) * apply_mask
    scale = 1.0 + (torch.empty(n, device=device).uniform_(*scale_range) - 1.0) * apply_mask
    cos_a, sin_a = torch.cos(angle) / scale, torch.sin(angle) / scale
    if translate_frac > 0.0:
        tx = (torch.rand(n, device=device) * 2.0 - 1.0) * translate_frac * apply_mask
        ty = (torch.rand(n, device=device) * 2.0 - 1.0) * translate_frac * apply_mask
    else:
        tx = torch.zeros_like(cos_a)
        ty = torch.zeros_like(cos_a)
    theta = torch.stack(
        [
            torch.stack([cos_a, -sin_a, tx], dim=1),
            torch.stack([sin_a, cos_a, ty], dim=1),
        ],
        dim=1,
    )
    try:
        grid = F.affine_grid(theta, list(images.shape), align_corners=False)
        aug_images = F.grid_sample(
            images, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        aug_labels = F.grid_sample(
            labels.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        )
        return aug_images, aug_labels.squeeze(1).long()
    except NotImplementedError:
        # Fallback if a backend does not implement border padding in grid_sample.
        grid = F.affine_grid(theta.cpu(), list(images.shape), align_corners=False)
        aug_images = F.grid_sample(
            images.cpu(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).to(device)
        aug_labels = F.grid_sample(
            labels.cpu().unsqueeze(1).float(),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).to(device)
        return aug_images, aug_labels.squeeze(1).long()


def git_commit_hash(root: Path = PROJECT_ROOT) -> str | None:
    """Returns short git commit hash, or falls back to CMR_GIT_COMMIT."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        commit = proc.stdout.strip() or None if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        commit = None
    if commit is None:
        commit = os.environ.get("CMR_GIT_COMMIT", "").strip() or None
    return commit


def compute_split_hash(data_dir: Path) -> str:
    """Returns SHA-256 of canonical JSON in preprocess_split.json, or raw bytes if invalid JSON."""
    split_file = data_dir / "preprocess_split.json"
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Missing {split_file}. Run 'cmr preprocess' before training."
        )
    raw = split_file.read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return hashlib.sha256(raw).hexdigest()
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_run_dir(runs_root: Path, name: str | None = None) -> Path:
    """Creates outputs/runs/<name> without reusing an existing directory."""
    if name is not None:
        validate_safe_name(name, "run name")
    stem = name or time.strftime("unet-%Y%m%d-%H%M%S")
    runs_root.mkdir(parents=True, exist_ok=True)
    candidate = runs_root / stem
    counter = 1
    while True:
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            counter += 1
            candidate = runs_root / f"{stem}-{counter}"


def _atomic_torch_save(payload: dict[str, Any], dest: Path) -> None:
    """Saves a PyTorch checkpoint atomically via a temp file in the same folder."""
    with tempfile.NamedTemporaryFile(
        prefix=f".{dest.name}.tmp-", dir=dest.parent, delete=False
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(dest: Path, text: str) -> None:
    """Writes text atomically via a temp file in the same folder."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{dest.name}.tmp-", dir=dest.parent, delete=False
    ) as handle:
        tmp_path = Path(handle.name)
        handle.write(text)
    try:
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _history_row(
    epoch: int,
    lr: float,
    train_loss: float,
    val_loss: float,
    train_cm: np.ndarray,
    val_cm: np.ndarray,
) -> dict[str, Any]:
    t, v = summarize(train_cm), summarize(val_cm)
    row: dict[str, Any] = {
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_dice": t["mean_dice"],
        "val_dice": v["mean_dice"],
        "train_miou": t["miou"],
        "val_miou": v["miou"],
        "train_pa": t["pa"],
        "val_pa": v["pa"],
    }
    for c in FOREGROUND:
        cname = CLASS_NAMES[c]
        row[f"val_dice_{cname}"] = v["dice"][cname]
        row[f"val_iou_{cname}"] = v["iou"][cname]
    return row


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device_cfg: DeviceConfig,
) -> tuple[float, np.ndarray]:
    """Computes validation loss and global confusion matrix over loader."""
    model.eval()
    total_loss = 0.0
    cm = np.zeros((4, 4), dtype=np.int64)
    total_samples = 0
    for images, labels in loader:
        images = images.to(device_cfg.device, non_blocking=device_cfg.pin_memory)
        labels = labels.to(device_cfg.device, non_blocking=device_cfg.pin_memory)
        with autocast(device_cfg):
            logits = model(images)
        loss = criterion(logits, labels)
        batch_n = images.size(0)
        total_loss += float(loss.item()) * batch_n
        total_samples += batch_n
        cm += confusion_matrix(logits.argmax(dim=1), labels)
    return total_loss / max(total_samples, 1), cm


def _read_history(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {
        key: np.array([float(r[key]) if r[key] not in ("", None) else float("nan") for r in rows])
        for key in rows[0]
    }


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _sync_device(cfg_device: DeviceConfig) -> None:
    """Synchronizes CUDA or MPS before reading wall-clock timers."""
    if cfg_device.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(cfg_device.device)
    elif (
        cfg_device.device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "synchronize")
    ):
        torch.mps.synchronize()


def _peak_memory_mb(cfg_device: DeviceConfig) -> float | None:
    """Returns peak memory usage in MB for CUDA, MPS, or host process."""
    try:
        if cfg_device.device.type == "cuda" and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(cfg_device.device) / (1024**2))
        if cfg_device.device.type == "mps" and hasattr(torch, "mps"):
            if hasattr(torch.mps, "driver_allocated_memory"):
                return float(torch.mps.driver_allocated_memory() / (1024**2))
            if hasattr(torch.mps, "current_allocated_memory"):
                return float(torch.mps.current_allocated_memory() / (1024**2))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
        divisor = (1024**2) if sys.platform == "darwin" else 1024.0
        return float(rss / divisor)
    except Exception:
        return None


def train_unet(
    config: dict[str, Any],
    *,
    data_dir: Path | str,
    runs_dir: Path | str,
    run_name: str | None = None,
    device_cfg: DeviceConfig | None = None,
    limit: int | None = None,
    track: bool = True,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    experiment_name: str = "cmr-unet2d",
    register: bool = False,
    register_alias: str | None = "champion",
    model_name: str = "cmr-unet2d",
    group_name: str | None = None,
    parent_run_id: str | None = None,
    tracker: SafeTracker | None = None,
    evaluate_test: bool = True,
    epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
) -> Path:
    """Trains 2D U-Net and writes best.pt, config.yaml, history.csv, tb/, curves.png, metrics.json."""
    seed = int(config.get("seed", 42))

    model_cfg = config.get("model", config)
    train_cfg = config.get("train", config)
    epochs = int(train_cfg.get("epochs", 60))
    batch_size = int(train_cfg.get("batch_size", 64))
    slice_context = int(train_cfg.get("slice_context", 1))
    translate_frac = float(train_cfg.get("translate_frac", 0.0))
    intensity_aug = bool(train_cfg.get("intensity_aug", False))
    oversample_small = bool(train_cfg.get("oversample_small", False))
    ce_weight = float(train_cfg.get("ce_weight", 1.0))
    dice_weight = float(train_cfg.get("dice_weight", 1.0))
    dice_mode = str(train_cfg.get("dice_mode", "batch")).lower()
    ce_mode = str(train_cfg.get("ce_mode", "standard")).lower()
    topk_frac = float(train_cfg.get("topk_frac", 0.2))
    focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
    tversky_beta = float(train_cfg.get("tversky_beta", 0.5))
    class_weights_raw = train_cfg.get("class_weights", None)
    class_weights = None if class_weights_raw is None else [float(w) for w in class_weights_raw]
    num_classes = int(model_cfg.get("num_classes", 4))
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if slice_context not in (1, 3):
        raise ValueError(f"train.slice_context must be 1 or 3, got {slice_context}")
    if translate_frac < 0.0:
        raise ValueError(f"train.translate_frac must be >= 0, got {translate_frac}")
    # Validates loss and extra-source options before creating the run directory.
    criterion = DiceCELoss(
        num_classes,
        ce_weight,
        dice_weight,
        dice_mode=dice_mode,
        ce_mode=ce_mode,
        topk_frac=topk_frac,
        focal_gamma=focal_gamma,
        tversky_beta=tversky_beta,
        class_weights=class_weights,
    )
    extra_source_specs = parse_extra_sources(train_cfg.get("extra_sources"))
    extra_sources_normalized = normalize_extra_sources_config(extra_source_specs)
    extra_sources_json = json.dumps(extra_sources_normalized, sort_keys=True, separators=(",", ":"))
    extra_manifest_sha256 = compute_extra_manifests_sha256(extra_source_specs)
    if run_name is not None:
        validate_safe_name(run_name, "run name")
    if group_name is not None:
        validate_safe_name(group_name, "group name")

    cfg_device = device_cfg or get_device_config()
    data_path = Path(data_dir)
    split_hash = compute_split_hash(data_path)
    commit = git_commit_hash()

    run_dir = make_run_dir(Path(runs_dir), run_name)

    # Sets up tracking before seeding so tracking never touches RNG state.
    owns_tracker = tracker is None
    env_tags: dict[str, str] = {}
    if track or tracker is not None:
        try:
            env_tags = collect_environment_tags(
                repo_root=PROJECT_ROOT,
                data_manifest=data_path / "preprocess_split.json",
                config=config,
                seed=seed,
                device=str(cfg_device.device),
            )
        except Exception as exc:
            warnings.warn(
                f"Collecting environment tags failed ({type(exc).__name__}: {exc}); continuing.",
                RuntimeWarning,
                stacklevel=2,
            )
            env_tags = {}

    run_tags: dict[str, Any] = {
        **env_tags,
        "cmr.command": "train",
        "cmr.split": "train_val",
        "cmr.run_dir": run_dir.name,
        "cmr.split_sha256": split_hash,
        "cmr.preprocess_version": PIPELINE_VERSION,
        "data.extra_sources": extra_sources_json,
        "data.extra_manifest_sha256": extra_manifest_sha256,
        "perf.num_workers": str(cfg_device.num_workers),
        "perf.pin_memory": "true" if cfg_device.pin_memory else "false",
        "perf.batch_size": str(batch_size),
        "perf.amp_dtype": str(cfg_device.amp_dtype),
        "perf.compile": "true" if cfg_device.compile else "false",
    }
    if config.get("ablation_step"):
        run_tags["cmr.ablation_step"] = str(config["ablation_step"])
    if group_name is not None:
        run_tags["cmr.group"] = group_name
        run_tags["cmr.group_role"] = "member"

    if tracker is not None:
        active_tracker = tracker
        active_tracker.set_tags(run_tags)
    else:
        active_tracker = SafeTracker(
            experiment_name,
            run_name=run_dir.name,
            tracking_uri=tracking_uri,
            local_root=local_root or tracking_root(),
            parent_run_id=parent_run_id,
            tags=run_tags,
            tag_prefix="cmr",
            enabled=track,
            log_system_metrics=True,
            system_metrics_interval=5.0,
        )
        active_tracker.start()

    run_status = "FINISHED"
    try:
        active_tracker.log_params(config)
        if limit is not None:
            active_tracker.log_params({"runtime.limit": limit}, flatten=False)

        # Seed RNGs after tracking initialization to guarantee exact numerical invariance.
        seed_everything(seed)
        extra_case_log: list[list[str]] = []
        train_set, source_weights, extra_train_slices = build_train_dataset(
            data_path,
            extra_source_specs,
            seed=seed,
            limit=limit,
            slice_context=slice_context,
            case_log=extra_case_log,
        )
        val_set = ACDCDataset(data_path / "val", limit=limit, slice_context=slice_context)
        extra_tags = {"data.extra_train_slices": str(extra_train_slices)}
        if any(spec.n_cases is not None for spec in extra_source_specs):
            extra_tags["data.extra_n_cases"] = json.dumps(
                [spec.n_cases for spec in extra_source_specs], separators=(",", ":")
            )
        active_tracker.set_tags(extra_tags)

        lr = float(train_cfg.get("lr", 1e-3))
        warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
        weight_decay = float(train_cfg.get("weight_decay", 1e-4))
        eta_min = float(train_cfg.get("eta_min", 1e-6))
        use_augment = bool(train_cfg.get("use_augment", True))
        augment_prob = float(train_cfg.get("augment_prob", 0.5))
        rotate_angle = float(train_cfg.get("rotate_angle", 15))
        scale_range_raw = train_cfg.get("scale_range", (0.9, 1.1))
        scale_range = (float(scale_range_raw[0]), float(scale_range_raw[1]))

        in_channels = slice_context if slice_context > 1 else int(model_cfg.get("in_channels", 1))
        flat_model_config = {
            "seed": seed,
            "architecture": str(model_cfg.get("architecture", "unet")),
            "in_channels": in_channels,
            "slice_context": slice_context,
            "num_classes": num_classes,
            "init_features": int(model_cfg.get("init_features", 32)),
            "target_size": list(model_cfg.get("target_size", [256, 256])),
            "pixel_mm": float(model_cfg.get("pixel_mm", 1.25)),
            "preprocess_version": PIPELINE_VERSION,
            "split_sha256": split_hash,
            "git_commit": commit,
        }

        data_record = {
            **(config.get("data") if isinstance(config.get("data"), dict) else {}),
            "extra_sources": extra_sources_json,
            "extra_train_slices": extra_train_slices,
            "extra_manifest_sha256": extra_manifest_sha256,
        }
        run_config = {
            **config,
            "data": data_record,
            "runtime": {
                "run_dir": run_dir.name,
                "device": str(cfg_device.device),
                "amp_dtype": str(cfg_device.amp_dtype),
                "compile": cfg_device.compile,
                "num_workers": cfg_device.num_workers,
                "pin_memory": cfg_device.pin_memory,
                "batch_size": batch_size,
                "limit": limit,
                "git_commit": commit,
                "split_sha256": split_hash,
                "torch_version": str(torch.__version__),
                "python_version": platform.python_version(),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mlflow_run_id": active_tracker.run_id,
                "group_name": group_name,
            },
        }
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(run_config, sort_keys=False),
            encoding="utf-8",
        )
        if extra_source_specs:
            _atomic_write_text(
                run_dir / "extra_cases.json",
                json.dumps(
                    {"sources": [{"index": i, "case_ids": ids} for i, ids in enumerate(extra_case_log)]},
                    indent=2,
                )
                + "\n",
            )

        if cfg_device.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(cfg_device.device)

        shuffle_gen = torch.Generator().manual_seed(seed)
        dl_kwargs = dataloader_kwargs(cfg_device)
        train_loader = build_train_loader(
            train_set,
            batch_size=batch_size,
            shuffle_gen=shuffle_gen,
            dl_kwargs=dl_kwargs,
            oversample_small=oversample_small,
            num_classes=flat_model_config["num_classes"],
            source_weights=source_weights,
        )
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **dl_kwargs)

        model = build_model(flat_model_config, device=cfg_device.device)
        probe = torch.zeros((1, int(flat_model_config.get("in_channels", 1)), *train_set[0][0].shape[-2:]))
        model = maybe_compile(model, cfg_device, example_input=probe)
        optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
        if optimizer_name == "adamw":
            optimizer: optim.Optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "adam":
            optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            raise ValueError(f"train.optimizer must be 'adamw' or 'adam', got {optimizer_name!r}")

        scheduler_name = str(train_cfg.get("scheduler", "cosine")).lower()
        if scheduler_name not in ("cosine", "constant"):
            raise ValueError(f"train.scheduler must be 'cosine' or 'constant', got {scheduler_name!r}")
        effective_warmup = min(warmup_epochs, max(epochs - 1, 0))
        if scheduler_name == "constant":
            scheduler: optim.lr_scheduler.LRScheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        elif effective_warmup > 0:
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[
                    optim.lr_scheduler.LinearLR(
                        optimizer, start_factor=0.01, end_factor=1.0, total_iters=effective_warmup
                    ),
                    optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(epochs - effective_warmup, 1), eta_min=eta_min
                    ),
                ],
                milestones=[effective_warmup],
            )
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(epochs, 1), eta_min=eta_min
            )

        ckpt_path = run_dir / "best.pt"
        history_path = run_dir / "history.csv"
        with history_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=HISTORY_FIELDS).writeheader()

        writer = SummaryWriter(log_dir=str(run_dir / "tb"))
        best_dice = -1.0
        best_epoch = 0
        best_val_summary: dict[str, Any] = {}
        epoch_times: list[float] = []
        data_wait_times: list[float] = []
        compute_times: list[float] = []
        throughput_values: list[float] = []
        train_t0 = time.perf_counter()
        peak_mem_mb: float | None = None

        try:
            for epoch in range(1, epochs + 1):
                if cfg_device.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(cfg_device.device)

                _sync_device(cfg_device)
                ep_t0 = time.perf_counter()
                model.train()
                current_lr = float(optimizer.param_groups[0]["lr"])
                loss_sum = 0.0
                seen_samples = 0
                train_cm = np.zeros((4, 4), dtype=np.int64)
                data_wait_s = 0.0
                compute_s = 0.0

                train_loop_t0 = time.perf_counter()
                batch_wait_t0 = train_loop_t0
                for images, labels in tqdm(
                    train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", mininterval=2.0, leave=False
                ):
                    _sync_device(cfg_device)
                    batch_ready_t = time.perf_counter()
                    data_wait_s += batch_ready_t - batch_wait_t0
                    comp_t0 = batch_ready_t

                    images = images.to(cfg_device.device, non_blocking=cfg_device.pin_memory)
                    labels = labels.to(cfg_device.device, non_blocking=cfg_device.pin_memory)
                    if use_augment:
                        images, labels = augment_batch(
                            images,
                            labels,
                            rotate_angle,
                            scale_range,
                            augment_prob,
                            translate_frac=translate_frac,
                        )
                    if intensity_aug:
                        images = apply_intensity_aug(images)
                    optimizer.zero_grad(set_to_none=True)
                    with autocast(cfg_device):
                        logits = model(images)
                    loss = criterion(logits, labels)
                    loss.backward()
                    optimizer.step()

                    _sync_device(cfg_device)
                    compute_s += time.perf_counter() - comp_t0

                    batch_n = images.size(0)
                    loss_sum += float(loss.item()) * batch_n
                    seen_samples += batch_n
                    train_cm += confusion_matrix(logits.detach().argmax(dim=1), labels)
                    _sync_device(cfg_device)
                    batch_wait_t0 = time.perf_counter()

                _sync_device(cfg_device)
                train_loop_s = max(time.perf_counter() - train_loop_t0, 1e-9)
                slices_per_sec = float(seen_samples / train_loop_s)

                scheduler.step()
                train_loss = loss_sum / max(seen_samples, 1)
                val_loss, val_cm = evaluate_loader(model, val_loader, criterion, cfg_device)
                row = _history_row(epoch, current_lr, train_loss, val_loss, train_cm, val_cm)
                _sync_device(cfg_device)
                ep_seconds = float(time.perf_counter() - ep_t0)
                epoch_times.append(ep_seconds)
                data_wait_times.append(float(data_wait_s))
                compute_times.append(float(compute_s))
                throughput_values.append(slices_per_sec)
                cur_mem = _peak_memory_mb(cfg_device)
                if cur_mem is not None:
                    peak_mem_mb = cur_mem if peak_mem_mb is None else max(peak_mem_mb, cur_mem)

                row["epoch_seconds"] = ep_seconds
                row["data_wait_seconds"] = float(data_wait_s)
                row["compute_seconds"] = float(compute_s)
                row["slices_per_second"] = slices_per_sec
                row["peak_memory_mb"] = cur_mem if cur_mem is not None else ""

                with history_path.open("a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=HISTORY_FIELDS).writerow(row)

                if epoch == 1:
                    active_tracker.set_tags({"perf.first_epoch_seconds": f"{ep_seconds:.4f}"})

                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("loss/val", val_loss, epoch)
                writer.add_scalar("dice/train", row["train_dice"], epoch)
                writer.add_scalar("dice/val", row["val_dice"], epoch)
                writer.add_scalar("miou/train", row["train_miou"], epoch)
                writer.add_scalar("miou/val", row["val_miou"], epoch)
                writer.add_scalar("pa/train", row["train_pa"], epoch)
                writer.add_scalar("pa/val", row["val_pa"], epoch)
                writer.add_scalar("lr", current_lr, epoch)
                for c in FOREGROUND:
                    cname = CLASS_NAMES[c]
                    writer.add_scalar(f"val_dice/{cname}", row[f"val_dice_{cname}"], epoch)

                epoch_metrics: dict[str, float] = {
                    "train/loss": float(train_loss),
                    "val/loss": float(val_loss),
                    "train/global_dice": float(row["train_dice"]),
                    "val/global_dice": float(row["val_dice"]),
                    "train/miou": float(row["train_miou"]),
                    "val/miou": float(row["val_miou"]),
                    "train/pa": float(row["train_pa"]),
                    "val/pa": float(row["val_pa"]),
                    "lr": float(current_lr),
                    "time/epoch_seconds": ep_seconds,
                    "time/data_wait_seconds": float(data_wait_s),
                    "time/compute_seconds": float(compute_s),
                    "perf/slices_per_second": slices_per_sec,
                }
                for c in FOREGROUND:
                    cname = CLASS_NAMES[c]
                    epoch_metrics[f"val/global_dice_{cname}"] = float(row[f"val_dice_{cname}"])
                    epoch_metrics[f"val/iou_{cname}"] = float(row[f"val_iou_{cname}"])
                if cur_mem is not None:
                    epoch_metrics["memory/peak_mb"] = cur_mem
                active_tracker.log_metrics(epoch_metrics, step=epoch)

                val_dice = float(row["val_dice"])
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | loss {train_loss:.4f}/{val_loss:.4f} | "
                    f"Dice {row['train_dice']:.4f}/{val_dice:.4f} | mIoU {row['val_miou']:.4f} | "
                    f"lr {current_lr:.2e}"
                )
                if math.isnan(best_dice) or val_dice > best_dice or best_epoch == 0:
                    best_dice = val_dice
                    best_epoch = epoch
                    best_val_summary = summarize(val_cm)
                    _atomic_torch_save(
                        {
                            "epoch": epoch,
                            "model_state_dict": unwrap_model(model).state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_dice": best_dice,
                            "config": flat_model_config,
                            "mlflow_run_id": active_tracker.run_id,
                        },
                        ckpt_path,
                    )
                clear_cache(cfg_device)
                if epoch_callback is not None:
                    epoch_callback(epoch, epoch_metrics)
        finally:
            writer.close()
            history = _read_history(history_path)
            if history:
                plot_training_curves(history, run_dir / "curves.png", best_epoch=best_epoch or None)

        total_seconds = float(time.perf_counter() - train_t0)
        metrics_payload: dict[str, Any] = {
            "best_epoch": best_epoch,
            "best_val_dice": best_dice,
            "val": best_val_summary,
            "train_slices": len(train_set),
            "extra_train_slices": extra_train_slices,
            "val_slices": len(val_set),
            "device": str(cfg_device.device),
            "git_commit": commit,
            "split_sha256": split_hash,
            "mlflow_run_id": active_tracker.run_id,
            "group_name": group_name,
            "timing": {
                "total_seconds": total_seconds,
                "first_epoch_seconds": epoch_times[0] if epoch_times else None,
                "mean_epoch_seconds": float(np.mean(epoch_times)) if epoch_times else None,
                "mean_data_wait_seconds": float(np.mean(data_wait_times)) if data_wait_times else None,
                "mean_compute_seconds": float(np.mean(compute_times)) if compute_times else None,
                "mean_slices_per_second": float(np.mean(throughput_values)) if throughput_values else None,
                "epoch_seconds": epoch_times,
            },
            "runtime": {
                "num_workers": cfg_device.num_workers,
                "pin_memory": cfg_device.pin_memory,
                "batch_size": batch_size,
                "amp_dtype": str(cfg_device.amp_dtype),
                "compile": cfg_device.compile,
            },
            "peak_memory_mb": peak_mem_mb,
        }
        test_dir = data_path / "test"
        if evaluate_test and test_dir.is_dir() and ckpt_path.is_file():
            try:
                test_set = ACDCDataset(test_dir, limit=limit, slice_context=slice_context)
                test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **dl_kwargs)
                best_model, _ = load_checkpoint(ckpt_path, device=cfg_device.device)
                test_loss, test_cm = evaluate_loader(best_model, test_loader, criterion, cfg_device)
                metrics_payload["test"] = {"loss": test_loss, **summarize(test_cm)}
            except (FileNotFoundError, ValueError):
                pass

        _atomic_write_text(
            run_dir / "metrics.json",
            json.dumps(_sanitize_json(metrics_payload), indent=2, allow_nan=False) + "\n",
        )

        final_metrics: dict[str, float | int | None] = {
            "best/epoch": best_epoch,
            "best/val_global_dice": best_dice,
            "time/total_seconds": total_seconds,
            "time/first_epoch_seconds": epoch_times[0] if epoch_times else None,
            "time/mean_epoch_seconds": float(np.mean(epoch_times)) if epoch_times else None,
            "time/mean_data_wait_seconds": float(np.mean(data_wait_times)) if data_wait_times else None,
            "time/mean_compute_seconds": float(np.mean(compute_times)) if compute_times else None,
            "perf/mean_slices_per_second": float(np.mean(throughput_values)) if throughput_values else None,
            "memory/peak_mb": peak_mem_mb,
        }
        if isinstance(best_val_summary.get("dice"), dict):
            for cname, val in best_val_summary["dice"].items():
                final_metrics[f"best/val_global_dice_{cname}"] = val
        if "test" in metrics_payload and isinstance(metrics_payload["test"], dict):
            t_res = metrics_payload["test"]
            final_metrics["test/loss"] = t_res.get("loss")
            final_metrics["test/global_dice"] = t_res.get("mean_dice")
            final_metrics["test/miou"] = t_res.get("miou")
            if isinstance(t_res.get("dice"), dict):
                for cname, val in t_res["dice"].items():
                    final_metrics[f"test/global_dice_{cname}"] = val

        active_tracker.log_metrics(final_metrics)
        active_tracker.log_artifact(run_dir / "config.yaml")
        active_tracker.log_artifact(history_path)
        active_tracker.log_artifact(run_dir / "curves.png")
        active_tracker.log_artifact(run_dir / "metrics.json")
        if ckpt_path.is_file():
            if register:
                ver = active_tracker.register_artifact_model(
                    model_name,
                    ckpt_path,
                    artifact_path="model",
                    alias=register_alias,
                )
                if ver is not None:
                    active_tracker.set_tags(
                        {
                            "cmr.registered_model": model_name,
                            "cmr.registered_version": ver,
                            "cmr.registered_alias": register_alias or "",
                        }
                    )
            else:
                active_tracker.log_artifact(ckpt_path, artifact_path="model")
    except BaseException:
        run_status = "FAILED"
        raise
    finally:
        if owns_tracker:
            active_tracker.end(status=run_status)
        clear_cache(cfg_device)

    return run_dir


def train_unet_seeds(
    config: dict[str, Any],
    *,
    seeds: Sequence[int],
    data_dir: Path | str,
    runs_dir: Path | str,
    group_name: str | None = None,
    device_cfg: DeviceConfig | None = None,
    limit: int | None = None,
    track: bool = True,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    experiment_name: str = "cmr-unet2d",
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Trains 2D U-Net across multiple seeds under one group tag and summarizes mean ± SD."""
    resolved_group = (
        validate_safe_name(group_name, "group name")
        if group_name is not None
        else time.strftime("unet-group-%Y%m%d-%H%M%S")
    )
    runs_root = Path(runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)

    def _run_one(seed: int, grp: str, parent_id: str | None) -> dict[str, Any]:
        seed_cfg = {**config, "seed": int(seed)}
        rdir = train_unet(
            seed_cfg,
            data_dir=data_dir,
            runs_dir=runs_root,
            run_name=f"{grp}-seed{seed}",
            device_cfg=device_cfg,
            limit=limit,
            track=track,
            tracking_uri=tracking_uri,
            local_root=local_root,
            experiment_name=experiment_name,
            group_name=grp,
            parent_run_id=parent_id,
            evaluate_test=evaluate_test,
        )
        m_data = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
        flat_metrics: dict[str, float | int | None] = {
            "best_val_dice": m_data.get("best_val_dice"),
            "best_epoch": m_data.get("best_epoch"),
            "total_seconds": (m_data.get("timing") or {}).get("total_seconds"),
            "peak_memory_mb": m_data.get("peak_memory_mb"),
        }
        val_dice_map = (m_data.get("val") or {}).get("dice") or {}
        for cname, val in val_dice_map.items():
            flat_metrics[f"val_dice_{cname}"] = val
        if isinstance(m_data.get("test"), dict):
            flat_metrics["test_dice"] = m_data["test"].get("mean_dice")
            for cname, val in (m_data["test"].get("dice") or {}).items():
                flat_metrics[f"test_dice_{cname}"] = val
        return {
            "run_dir": str(rdir),
            "mlflow_run_id": m_data.get("mlflow_run_id"),
            "metrics": flat_metrics,
        }

    payload = run_seed_group(
        seeds,
        _run_one,
        group_name=resolved_group,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        local_root=local_root or tracking_root(),
        tag_prefix="cmr",
        extra_tags={"cmr.command": "train"},
        enabled=track,
    )
    summary_path = runs_root / f"{resolved_group}_summary.json"
    _atomic_write_text(
        summary_path,
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n",
    )
    payload["summary_path"] = str(summary_path)
    return payload
