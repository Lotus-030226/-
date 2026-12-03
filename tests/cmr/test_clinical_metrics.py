"""Unit tests for cmr.clinical.metrics."""
from __future__ import annotations

import math

import numpy as np
import pytest

from cmr.clinical.metrics import (
    G11_FEATURES,
    MYOCARDIAL_DENSITY_G_ML,
    compute_bsa_mosteller,
    extract_g11_values,
    measure_global,
    paired_metric_errors,
    summarize_regional,
)


def test_mosteller_bsa_and_missing_inputs() -> None:
    assert compute_bsa_mosteller(180.0, 80.0) == pytest.approx(math.sqrt(180.0 * 80.0 / 3600.0))
    assert compute_bsa_mosteller(None, 80.0) is None
    assert compute_bsa_mosteller(180.0, None) is None


def test_measure_global_exact_volumes_ef_mass_and_g11() -> None:
    ed = np.zeros((20, 20, 5), dtype=np.uint8)
    es = np.zeros((20, 20, 5), dtype=np.uint8)

    # Voxel volume = 2 * 2 * 10 = 40 mm^3 = 0.04 mL
    affine = np.diag([2.0, 2.0, 10.0, 1.0])
    ed[2:12, 2:12, :] = 3  # 500 voxels -> 20.0 mL LV EDV
    es[4:10, 4:10, :] = 3  # 180 voxels -> 7.2 mL LV ESV
    ed[12:17, 2:12, :] = 2  # 250 voxels -> 10.0 mL MYO ED -> 10.5 g
    es[12:17, 2:12, :] = 2  # 250 voxels -> 10.0 mL MYO ES
    ed[2:12, 13:18, :] = 1  # 250 voxels -> 10.0 mL RV EDV
    es[4:10, 13:18, :] = 1  # 150 voxels -> 6.0 mL RV ESV

    feats = measure_global(ed, es, affine, height_cm=180.0, weight_kg=80.0, coverage_complete=True)
    assert feats["lv_edv_ml"]["value"] == pytest.approx(20.0)
    assert feats["lv_esv_ml"]["value"] == pytest.approx(7.2)
    assert feats["lv_ef_pct"]["value"] == pytest.approx((20.0 - 7.2) / 20.0 * 100.0)
    assert feats["lv_mass_ed_g"]["value"] == pytest.approx(10.0 * MYOCARDIAL_DENSITY_G_ML)
    assert feats["rv_ef_pct"]["value"] == pytest.approx(40.0)

    g11 = extract_g11_values(feats)
    assert g11.shape == (len(G11_FEATURES),)
    assert np.isfinite(g11).all()


def test_missing_metrics_stay_none_not_zero() -> None:
    ed = np.zeros((10, 10, 3), dtype=np.uint8)
    es = np.zeros((10, 10, 3), dtype=np.uint8)
    ed[2:6, 2:6, :] = 3
    es[3:5, 3:5, :] = 3
    affine = np.diag([1.0, 1.0, 10.0, 1.0])

    feats = measure_global(ed, es, affine, height_cm=None, weight_kg=None, coverage_complete=False)
    assert feats["rv_edv_ml"]["value"] is None
    assert feats["rv_ef_pct"]["value"] is None
    assert feats["bsa_m2"]["value"] is None
    assert feats["lv_edvi_ml_m2"]["value"] is None
    with pytest.raises(ValueError):
        extract_g11_values(feats)


def test_summarize_regional_and_paired_errors() -> None:
    rows = [
        {"segment_id": s, "status": "pass", "coverage_ratio": 1.0, "thickness_ED_median_mm": 8.0 + 0.1 * s, "wall_thickening_pct": 40.0 + s}
        for s in range(1, 17)
    ] + [
        {"segment_id": 17, "status": "unavailable", "coverage_ratio": 0.0, "thickness_ED_median_mm": None, "wall_thickening_pct": None}
    ]
    reg = summarize_regional(rows, local_ed_samples=[7.0, 8.5, 11.2])
    assert reg["ed_local_max_mm"]["value"] == pytest.approx(11.2)
    assert reg["ed_local_p95_mm"]["value"] is None
    assert reg["ed_local_p95_mm"]["status"] == "unavailable"
    assert reg["wt_segment_min_pct"]["source_segment_id"] == 1

    paired = paired_metric_errors(
        {"p1": {"lv_ef_pct": 60.0}, "p2": {"lv_ef_pct": 50.0}},
        {"p1": {"lv_ef_pct": 62.0}, "p2": {"lv_ef_pct": 48.0}},
        ["lv_ef_pct"],
    )
    assert paired["lv_ef_pct"]["mae"] == pytest.approx(2.0)
    assert paired["lv_ef_pct"]["bias"] == pytest.approx(0.0)
