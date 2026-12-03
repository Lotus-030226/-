"""Tests for cmr.seg.postproc and the probability output of UNetPredictor."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from cmr.seg.infer import UNetPredictor, prepare_volume, restore_labels
from cmr.seg.model import UNet
from cmr.seg.postproc import largest_component_3d, smooth_probs_through_plane, tta_average
from cmr.utils.device import get_device_config


def _labels_two_blobs() -> np.ndarray:
    lab = np.zeros((12, 12, 6), dtype=np.uint8)
    lab[1:6, 1:6, 1:5] = 3  # large
    lab[9:11, 9:11, 2:4] = 3  # small, separate
    lab[1:3, 9:11, 0:2] = 1  # single RV blob
    return lab


def test_lcc_keeps_largest_removes_small() -> None:
    out = largest_component_3d(_labels_two_blobs())
    assert (out[1:6, 1:6, 1:5] == 3).all()
    assert (out[9:11, 9:11, 2:4] == 0).all()
    assert (out[1:3, 9:11, 0:2] == 1).all()


def test_lcc_idempotent_and_empty_class() -> None:
    once = largest_component_3d(_labels_two_blobs())
    assert np.array_equal(largest_component_3d(once), once)
    assert not (once == 2).any()


def test_lcc_26_connectivity_diagonal() -> None:
    lab = np.zeros((4, 4, 4), dtype=np.uint8)
    lab[0, 0, 0] = 2
    lab[1, 1, 1] = 2
    assert np.array_equal(largest_component_3d(lab), lab)


def _rand_probs(k: int = 5) -> np.ndarray:
    rng = np.random.default_rng(0)
    p = rng.random((4, 6, 6, k)).astype(np.float32)
    return p / p.sum(axis=0, keepdims=True)


def test_smooth_sums_to_one_and_w0_identity() -> None:
    p = _rand_probs()
    out = smooth_probs_through_plane(p, 0.2)
    assert np.allclose(out.sum(axis=0), 1.0, atol=1e-5)
    assert np.array_equal(smooth_probs_through_plane(p, 0.0), p)


def test_smooth_edges_and_interior_weights() -> None:
    p = _rand_probs()
    w = 0.2
    out = smooth_probs_through_plane(p, w)
    assert np.allclose(out[..., 0], (1 - w) * p[..., 0] + w * p[..., 1], atol=1e-5)
    assert np.allclose(out[..., -1], (1 - w) * p[..., -1] + w * p[..., -2], atol=1e-5)
    assert np.allclose(out[..., 2], (1 - 2 * w) * p[..., 2] + w * p[..., 1] + w * p[..., 3], atol=1e-5)


@pytest.mark.parametrize("bad", [-0.1, 0.5, 0.7])
def test_smooth_rejects_bad_weight(bad: float) -> None:
    with pytest.raises(ValueError):
        smooth_probs_through_plane(_rand_probs(), bad)


def test_tta_equivariant_predictor_matches_no_tta() -> None:
    rng = np.random.default_rng(1)
    img = rng.random((8, 8)).astype(np.float32)

    def fake(x: np.ndarray) -> np.ndarray:  # pointwise, hence flip-equivariant
        p = np.stack([x, 1 - x, x**2, 1 - x**2])
        return p / p.sum(axis=0, keepdims=True)

    base = fake(img)
    out = tta_average(fake, img, ((), (0,), (1,), (0, 1)))
    assert np.allclose(out, base, atol=1e-6)
    assert np.allclose(tta_average(fake, img, ((),)), base, atol=1e-6)


def test_tta_batched_negative_axes() -> None:
    rng = np.random.default_rng(2)
    x = rng.random((3, 1, 8, 8)).astype(np.float32)

    def fake(a: np.ndarray) -> np.ndarray:
        p = np.concatenate([a, 1 - a, a**2, 1 - a**2], axis=1)
        return p / p.sum(axis=1, keepdims=True)

    out = tta_average(fake, x, ((), (-1,), (-2,), (-2, -1)))
    assert np.allclose(out, fake(x), atol=1e-6)


def test_predict_prepared_unchanged_and_probs_consistent() -> None:
    torch.manual_seed(0)
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    cpu = get_device_config("cpu")
    predictor = UNetPredictor(model=model, device_cfg=cpu, batch_size=2)
    vol = np.random.default_rng(3).random((20, 24, 3)).astype(np.float32)
    inputs, transform = prepare_volume(vol, (1.25, 1.25, 8.0))

    # Reference: the original argmax-of-logits implementation.
    with torch.inference_mode():
        pieces = [predictor.model(inputs[i : i + 2]).argmax(dim=1).to(torch.uint8).numpy() for i in range(0, 3, 2)]
    expected = restore_labels(np.concatenate(pieces, axis=0), transform)
    got, _ = predictor.predict_prepared(inputs, transform)
    assert got.dtype == expected.dtype and np.array_equal(got, expected)

    probs = predictor.predict_probs_prepared(inputs, transform)
    assert probs.shape == (3, 4, 256, 256) and probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def _fake_probs(x: np.ndarray) -> np.ndarray:
    p = np.concatenate([x, 1 - x, x**2 + 0.1, 1 - x**2], axis=1)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def test_shift_tta_identity_list_equals_no_tta() -> None:
    from cmr.seg.postproc import shift_tta_average

    x = np.random.default_rng(4).random((2, 1, 16, 16)).astype(np.float32)
    assert np.allclose(shift_tta_average(_fake_probs, x, [(0, 0)]), _fake_probs(x), atol=1e-7)


def test_shift_tta_equivariant_predictor_and_sums_to_one() -> None:
    from cmr.seg.postproc import shift_tta_average

    x = np.random.default_rng(5).random((2, 1, 16, 16)).astype(np.float32)
    shifts = [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]
    out = shift_tta_average(_fake_probs, x, shifts)  # pointwise predictor is shift-equivariant
    inner = (slice(None), slice(None), slice(3, -3), slice(3, -3))
    assert np.allclose(out[inner], _fake_probs(x)[inner], atol=1e-6)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)
    assert out.shape == _fake_probs(x).shape
