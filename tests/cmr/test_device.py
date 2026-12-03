"""Unit tests for cmr.utils.device cross-platform policies."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cmr.utils.device import (
    DeviceConfig,
    autocast,
    clear_cache,
    dataloader_kwargs,
    get_device_config,
    maybe_compile,
)


@pytest.mark.parametrize(
    ("preferred", "expected_dtype", "expected_pin", "expected_workers", "expected_compile"),
    [
        ("cpu", None, False, 0, False),
        ("mps", torch.bfloat16, False, 0, False),
        ("cuda", torch.bfloat16, True, 4, True),
    ],
)
def test_device_config_policies(
    preferred: str,
    expected_dtype: torch.dtype | None,
    expected_pin: bool,
    expected_workers: int,
    expected_compile: bool,
) -> None:
    cfg = get_device_config(preferred)
    assert isinstance(cfg, DeviceConfig)
    assert cfg.device.type == preferred
    assert cfg.amp_dtype is expected_dtype
    assert cfg.use_grad_scaler is False
    assert cfg.pin_memory is expected_pin
    assert cfg.num_workers == expected_workers
    assert cfg.compile is expected_compile
    assert dataloader_kwargs(cfg) == {"pin_memory": expected_pin, "num_workers": expected_workers}


def test_cpu_autocast_compile_and_clear_cache() -> None:
    cfg = get_device_config("cpu")
    model = nn.Linear(4, 2)
    assert maybe_compile(model, cfg) is model
    x = torch.randn(2, 4)
    with autocast(cfg):
        out = model(x)
    assert out.shape == (2, 2)
    clear_cache(cfg)


def test_maybe_compile_falls_back_to_eager_when_compile_fails(monkeypatch):
    import warnings
    import torch
    from cmr.utils import device as dev

    cfg = dev.DeviceConfig(
        device=torch.device("cpu"), amp_dtype=None, use_grad_scaler=False,
        pin_memory=False, num_workers=0, compile=True,
    )
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.BatchNorm2d(2))
    model.train()

    def broken_compile(m):
        def call(*a, **k):
            raise RuntimeError("toolchain missing")
        return call

    monkeypatch.setattr(torch, "compile", broken_compile)
    before = model[1].running_mean.clone()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = dev.maybe_compile(model, cfg, example_input=torch.zeros(1, 1, 8, 8))
    assert out is model
    assert model.training
    assert torch.equal(model[1].running_mean, before)
    assert any("eager" in str(w.message) for w in caught)


def test_cmr_amp_environment_override(monkeypatch):
    import torch
    from cmr.utils.device import _config_for_type

    monkeypatch.setenv("CMR_AMP", "fp16")
    assert _config_for_type("mps").amp_dtype == torch.float16
    monkeypatch.setenv("CMR_AMP", "fp32")
    assert _config_for_type("cuda").amp_dtype is None
    monkeypatch.setenv("CMR_AMP", "bad")
    import pytest
    with pytest.raises(ValueError):
        _config_for_type("cuda")
