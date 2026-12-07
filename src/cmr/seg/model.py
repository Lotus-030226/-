"""2D U-Net segmentation model matching the 20261028 checkpoint state_dict keys."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 Conv-BatchNorm-ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNet(nn.Module):
    """4-stage 2D U-Net with transposed-convolution upsampling."""

    def __init__(self, n_channels: int = 1, n_classes: int = 4, init_features: int = 32) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        f = init_features

        self.inc = DoubleConv(n_channels, f)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f, f * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 2, f * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 4, f * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f * 8, f * 16))

        self.up1 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(f * 16, f * 8)

        self.up2 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(f * 8, f * 4)

        self.up3 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(f * 4, f * 2)

        self.up4 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(f * 2, f)

        self.outc = nn.Conv2d(f, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5)
        x = self.conv1(torch.cat([x, x4], dim=1))
        x = self.up2(x)
        x = self.conv2(torch.cat([x, x3], dim=1))
        x = self.up3(x)
        x = self.conv3(torch.cat([x, x2], dim=1))
        x = self.up4(x)
        x = self.conv4(torch.cat([x, x1], dim=1))

        return self.outc(x)


def build_model(config: dict[str, Any], device: torch.device | str = "cpu") -> UNet:
    """Builds a 2D U-Net from a flat or nested model config dict."""
    model_cfg = config.get("model", config)
    return UNet(
        n_channels=int(model_cfg.get("in_channels", 1)),
        n_classes=int(model_cfg.get("num_classes", 4)),
        init_features=int(model_cfg.get("init_features", 32)),
    ).to(device)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Returns the underlying module if wrapped by torch.compile."""
    return getattr(model, "_orig_mod", model)


def _strip_compile_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(k.startswith("_orig_mod.") for k in state_dict):
        return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[UNet, dict[str, Any]]:
    """Loads a U-Net checkpoint without changing state_dict keys."""
    bundle = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(bundle, dict) or "model_state_dict" not in bundle:
        raise ValueError(f"Invalid checkpoint bundle: {path}")
    config = bundle.get("config", {})
    model = build_model(config, device=device)
    state_dict = _strip_compile_prefix(bundle["model_state_dict"])
    model.load_state_dict(state_dict, strict=True)
    return model.eval(), bundle
