"""2D U-Net inference on the v2 preprocessing grid with native-grid mask restoration."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
import torch

from cmr.data.preprocess import (
    CLIP_PERCENTILES,
    PIPELINE_VERSION,
    TARGET_SIZE,
    TARGET_SPACING_XY,
    center_crop_or_pad,
    normalize_intensity,
    resample_in_plane,
)
from cmr.seg.model import UNet, load_checkpoint
from cmr.utils.device import DeviceConfig, get_device_config

TRANSFORM_VERSION_V2 = "acdc_unet_v2_inplane125_clip_zscore_centercrop256_inverse_v1"


def valid_labels(data: np.ndarray, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Validates a 3D integer ACDC label array with values in {0, 1, 2, 3}."""
    arr = np.asarray(data)
    if arr.ndim != 3 or (shape is not None and tuple(arr.shape) != tuple(shape)):
        raise ValueError(f"Label shape must match expected 3D grid {shape}, got {arr.shape}")
    if not np.isfinite(arr).all() or not np.isin(arr, [0, 1, 2, 3]).all():
        raise ValueError("Labels must be integers in {0, 1, 2, 3}")
    return arr.astype(np.uint8)


def _checked_input(
    data: np.ndarray,
    spacing: np.ndarray | tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    vol = np.asarray(data, dtype=np.float32)
    sp = np.asarray(spacing, dtype=float)
    if vol.ndim != 3 or any(n < 1 for n in vol.shape) or not np.isfinite(vol).all():
        raise ValueError("MRI input must be a finite, nonempty 3D image")
    if sp.shape != (3,) or not np.isfinite(sp).all() or np.any(sp <= 0):
        raise ValueError("Positive 3D voxel spacing in mm is required")
    return vol, sp


def prepare_volume(
    data: np.ndarray,
    spacing: np.ndarray | tuple[float, float, float],
    slice_context: int = 1,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Transforms a 3D volume to (N, C, 256, 256) v2 model input and inverse metadata."""
    if slice_context not in (1, 3):
        raise ValueError(f"slice_context must be 1 or 3, got {slice_context}")
    vol, sp = _checked_input(data, spacing)
    resampled, _ = resample_in_plane(vol, None, sp)
    if not np.isfinite(resampled).all() or resampled.shape[2] != vol.shape[2]:
        raise ValueError("Invalid resampled image")

    lo, hi = np.percentile(resampled, CLIP_PERCENTILES)
    clipped = np.clip(resampled, lo, hi)
    mean, std = float(clipped.mean()), float(clipped.std())
    normalized = normalize_intensity(resampled).astype(np.float32)
    background = float(normalized.min())

    planes = [
        center_crop_or_pad(normalized[:, :, k], size=TARGET_SIZE, pad_value=background)
        for k in range(normalized.shape[2])
    ]
    if slice_context == 1:
        tensor = torch.from_numpy(np.ascontiguousarray(np.stack(planes))).unsqueeze(1)
    else:
        last = len(planes) - 1
        stacks = [
            np.stack([planes[max(k - 1, 0)], planes[k], planes[min(k + 1, last)]], axis=0)
            for k in range(len(planes))
        ]
        tensor = torch.from_numpy(np.ascontiguousarray(np.stack(stacks)))
    forward_zoom = np.array(resampled.shape) / np.array(vol.shape)
    inverse_zoom = np.array(vol.shape) / np.array(resampled.shape)

    transform: dict[str, Any] = {
        "version": TRANSFORM_VERSION_V2,
        "original_shape": list(vol.shape),
        "original_spacing_mm": sp.tolist(),
        "target_spacing_xy_mm": TARGET_SPACING_XY,
        "resampled_shape": list(resampled.shape),
        "forward_zoom_factors": forward_zoom.tolist(),
        "inverse_zoom_factors": inverse_zoom.tolist(),
        "clip_low": float(lo),
        "clip_high": float(hi),
        "normalization_mean": mean,
        "normalization_std": std,
        "pad_value": background,
        "model_input_size": [TARGET_SIZE, TARGET_SIZE],
    }
    return tensor, transform


def _embed_center(plane: np.ndarray, height: int, width: int, size: int = TARGET_SIZE) -> np.ndarray:
    """Inverse of center_crop_or_pad: embed a 256x256 prediction onto (height, width)."""
    out = np.zeros((height, width), dtype=plane.dtype)
    dy, dx = max((height - size) // 2, 0), max((width - size) // 2, 0)
    sy, sx = max((size - height) // 2, 0), max((size - width) // 2, 0)
    ch, cw = min(height, size), min(width, size)
    out[dy : dy + ch, dx : dx + cw] = plane[sy : sy + ch, sx : sx + cw]
    return out


def restore_labels(model_labels: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    """Restores (N, 256, 256) predicted labels back to the native 3D voxel grid."""
    expected = (int(transform["resampled_shape"][2]), TARGET_SIZE, TARGET_SIZE)
    labels = valid_labels(model_labels, shape=expected)
    h, w = int(transform["resampled_shape"][0]), int(transform["resampled_shape"][1])
    canvas = np.stack([_embed_center(plane, h, w, size=TARGET_SIZE) for plane in labels])
    resampled = np.ascontiguousarray(np.moveaxis(canvas, 0, 2))
    restored = ndimage.zoom(resampled, transform["inverse_zoom_factors"], order=0, grid_mode=False)
    return valid_labels(restored, shape=tuple(transform["original_shape"]))


class UNetPredictor:
    """Runs v2 2D U-Net inference and restores masks onto the native voxel grid."""

    def __init__(
        self,
        checkpoint: Path | str | None = None,
        *,
        model: UNet | None = None,
        device_cfg: DeviceConfig | None = None,
        batch_size: int = 8,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device_cfg = device_cfg or get_device_config()
        self.batch_size = int(batch_size)
        if model is not None:
            self.model = model.to(self.device_cfg.device).float().eval()
            self.slice_context = int(getattr(self.model, "n_channels", 1))
            self.checkpoint_meta: dict[str, Any] = {}
        elif checkpoint is not None:
            self.model, bundle = load_checkpoint(checkpoint, device=self.device_cfg.device)
            ckpt_cfg = bundle.get("config")
            if isinstance(ckpt_cfg, dict) and "preprocess_version" in ckpt_cfg:
                if ckpt_cfg["preprocess_version"] != PIPELINE_VERSION:
                    raise ValueError(
                        f"Unsupported checkpoint preprocess_version: {ckpt_cfg['preprocess_version']!r}. "
                        f"Expected {PIPELINE_VERSION!r}."
                    )
            if isinstance(ckpt_cfg, dict) and "slice_context" in ckpt_cfg:
                self.slice_context = int(ckpt_cfg["slice_context"])
            else:
                self.slice_context = int(getattr(self.model, "n_channels", 1))
            if self.slice_context not in (1, 3):
                raise ValueError(f"Unsupported checkpoint slice_context: {self.slice_context!r}")
            self.model = self.model.float().eval()
            self.checkpoint_meta = {
                "checkpoint_path": str(Path(checkpoint)),
                "epoch": bundle.get("epoch"),
                "best_dice": bundle.get("best_dice"),
                "slice_context": self.slice_context,
            }
        else:
            raise ValueError("Provide either checkpoint or model")

    def predict(
        self,
        image: np.ndarray,
        spacing: np.ndarray | tuple[float, float, float],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predicts a native-grid 3D uint8 mask from an image volume and spacing (mm)."""
        inputs, transform = prepare_volume(image, spacing, slice_context=self.slice_context)
        return self.predict_prepared(inputs, transform)

    def predict_prepared(
        self,
        inputs: torch.Tensor,
        transform: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Runs batched float32 inference on prepared slices and restores to native grid."""
        self._check_prepared(inputs, transform)
        restored = restore_labels(self._run_model(inputs, probs=False), transform)
        return restored, transform

    def _check_prepared(self, inputs: torch.Tensor, transform: dict[str, Any]) -> None:
        expected_channels = int(getattr(self.model, "n_channels", self.slice_context))
        if (
            not isinstance(inputs, torch.Tensor)
            or inputs.dtype != torch.float32
            or inputs.ndim != 4
            or inputs.shape[1] != expected_channels
            or tuple(inputs.shape[2:]) != (TARGET_SIZE, TARGET_SIZE)
            or inputs.shape[0] != int(transform["resampled_shape"][2])
            or not torch.isfinite(inputs).all()
        ):
            raise ValueError(
                f"Prepared input must match the (N, {expected_channels}, {TARGET_SIZE}, {TARGET_SIZE}) v2 grid"
            )

    def predict_probs_prepared(self, inputs: torch.Tensor, transform: dict[str, Any]) -> np.ndarray:
        """Returns float32 softmax probabilities (N, 4, 256, 256) on the model grid."""
        self._check_prepared(inputs, transform)
        return self._run_model(inputs, probs=True)

    def _run_model(self, inputs: torch.Tensor, *, probs: bool) -> np.ndarray:
        pieces: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, inputs.shape[0], self.batch_size):
                batch = inputs[start : start + self.batch_size].to(self.device_cfg.device)
                logits = self.model(batch)
                if logits.shape[1] != 4 or not torch.isfinite(logits).all():
                    raise ValueError("Invalid model logits")
                if probs:
                    pieces.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                else:
                    pieces.append(logits.argmax(dim=1).to(torch.uint8).cpu().numpy())
        return np.concatenate(pieces, axis=0)
