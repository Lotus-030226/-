"""Cross-platform PyTorch device configuration (CUDA > MPS > CPU)."""
from __future__ import annotations

import os
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from typing import ContextManager

import torch
import torch.nn as nn


@dataclass(frozen=True)
class DeviceConfig:
    """Device and runtime policy for training and inference."""

    device: torch.device
    amp_dtype: torch.dtype | None
    use_grad_scaler: bool
    pin_memory: bool
    num_workers: int
    compile: bool


_AMP_CHOICES = {"fp32": None, "none": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def _amp_override(default: torch.dtype | None) -> torch.dtype | None:
    """Returns the AMP dtype, or the one set by the environment variable CMR_AMP (fp32, fp16, bf16)."""
    raw = os.environ.get("CMR_AMP", "").strip().lower()
    if not raw:
        return default
    if raw not in _AMP_CHOICES:
        raise ValueError(f"CMR_AMP must be one of {sorted(_AMP_CHOICES)}, got {raw!r}")
    return _AMP_CHOICES[raw]


def _config_for_type(device_type: str, device_str: str | None = None) -> DeviceConfig:
    dev = torch.device(device_str or device_type)
    if device_type == "cuda":
        return DeviceConfig(
            device=dev,
            amp_dtype=_amp_override(torch.bfloat16),
            use_grad_scaler=False,
            pin_memory=True,
            num_workers=4,
            compile=True,
        )
    if device_type == "mps":
        return DeviceConfig(
            device=dev,
            # float16 autocast on MPS without a GradScaler collapses training to all-background
            # (measured on ACDC). bfloat16 trains like float32 and is 1.4x faster. CMR_AMP=fp32 opts out.
            amp_dtype=_amp_override(torch.bfloat16),
            use_grad_scaler=False,
            pin_memory=False,
            num_workers=0,
            compile=False,
        )
    if device_type == "cpu":
        return DeviceConfig(
            device=dev,
            amp_dtype=None,
            use_grad_scaler=False,
            pin_memory=False,
            num_workers=0,
            compile=False,
        )
    raise ValueError(f"Unsupported device type: {device_type}")


def get_device_config(preferred: str | None = None) -> DeviceConfig:
    """Selects cuda > mps > cpu unless preferred is explicitly specified."""
    if preferred is not None:
        dev = torch.device(preferred)
        return _config_for_type(dev.type, str(dev))
    if torch.cuda.is_available():
        return _config_for_type("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return _config_for_type("mps")
    return _config_for_type("cpu")


def autocast(cfg: DeviceConfig) -> ContextManager:
    """Returns an autocast context manager matching cfg."""
    if cfg.amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=cfg.device.type, dtype=cfg.amp_dtype, enabled=True)


def maybe_compile(
    model: nn.Module,
    cfg: DeviceConfig,
    example_input: torch.Tensor | None = None,
) -> nn.Module:
    """Compiles the model on CUDA only.

    With example_input, run one probe forward pass in eval mode.
    If compilation fails, warn and return the eager model.
    """
    if not (cfg.compile and hasattr(torch, "compile")):
        return model
    compiled = torch.compile(model)
    if example_input is None:
        return compiled
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), autocast(cfg):
            compiled(example_input.to(cfg.device))
    except Exception as exc:  # compiler toolchain errors vary by platform
        warnings.warn(f"torch.compile failed ({type(exc).__name__}: {exc!s:.200}); using eager mode.")
        torch._dynamo.reset()
        return model
    finally:
        model.train(was_training)
    return compiled


def clear_cache(cfg: DeviceConfig) -> None:
    """Release cached device memory when supported."""
    if cfg.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif cfg.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def dataloader_kwargs(cfg: DeviceConfig) -> dict[str, object]:
    """Returns DataLoader keyword arguments matching cfg."""
    return {"pin_memory": cfg.pin_memory, "num_workers": cfg.num_workers}


if __name__ == "__main__":
    cfg = get_device_config()
    print(cfg.device.type)
    print(cfg)
