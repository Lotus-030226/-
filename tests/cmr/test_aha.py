"""Unit tests for cmr.aha (RVIP, 16-segment mapping, Laplace 2D thickness, segment 17 N/A)."""
from __future__ import annotations

import numpy as np
import pytest

from cmr.aha.config import AHAConfig
from cmr.aha.run import run_aha
from cmr.aha.thickness import solve_laplace_potential_2d


def _synthetic_biventricular_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a synthetic 64x64x6 short-axis stack with LV ring + adjacent RV crescent."""
    ed = np.zeros((64, 64, 6), dtype=np.uint8)
    es = np.zeros((64, 64, 6), dtype=np.uint8)
    ii, jj = np.indices((64, 64))
    cx, cy = 32.0, 32.0

    # Varies LV radius from apex (k=0) to base (k=5) so apex/base split is unambiguous.
    for k in range(6):
        lv_r_ed = 7.0 + 0.8 * k
        myo_r_ed = lv_r_ed + 5.0  # 5 mm thickness at 1 mm spacing
        lv_r_es = lv_r_ed * 0.72
        myo_r_es = lv_r_es + 7.5  # systolic thickening

        dist_lv = np.hypot(ii - cx, jj - cy)
        # RV crescent touching septal side (+i side of LV myocardium).
        dist_rv = np.hypot(ii - (cx + myo_r_ed + 2.5), jj - cy)

        sl_ed = np.zeros((64, 64), dtype=np.uint8)
        sl_ed[dist_rv <= 9.0] = 1
        sl_ed[dist_lv <= myo_r_ed] = 2
        sl_ed[dist_lv <= lv_r_ed] = 3
        ed[:, :, k] = sl_ed

        sl_es = np.zeros((64, 64), dtype=np.uint8)
        sl_es[dist_rv <= 7.0] = 1
        sl_es[dist_lv <= myo_r_es] = 2
        sl_es[dist_lv <= lv_r_es] = 3
        es[:, :, k] = sl_es

    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    return ed, es, affine


def test_laplace_potential_and_run_aha_on_synthetic_heart() -> None:
    ed, es, affine = _synthetic_biventricular_masks()

    potential, solver_info = solve_laplace_potential_2d(ed[:, :, 3], affine)
    assert solver_info["status"] == "pass"
    assert solver_info["potential_min"] == pytest.approx(0.0)
    assert solver_info["potential_max"] == pytest.approx(1.0)
    assert np.isfinite(potential[ed[:, :, 3] == 2]).all()

    result = run_aha(ed, es, affine, case_id="SYN01", config=AHAConfig(), step_mm=0.2)
    rows = result["rows"]
    assert len(rows) == 17
    assert result["qc_status"] in ("pass", "warn")

    seg17 = next(r for r in rows if r["segment_id"] == 17)
    assert seg17["status"] == "unavailable"
    assert seg17["thickness_ED_median_mm"] is None
    assert seg17["thickness_ES_median_mm"] is None
    assert seg17["wall_thickening_pct"] is None

    valid_ed = [r["thickness_ED_median_mm"] for r in rows[:16] if r["thickness_ED_median_mm"] is not None]
    valid_wt = [r["wall_thickening_pct"] for r in rows[:16] if r["wall_thickening_pct"] is not None]
    assert len(valid_ed) == 16
    assert 3.0 < float(np.median(valid_ed)) < 7.5
    assert float(np.median(valid_wt)) > 10.0


def test_run_aha_handles_empty_mask_gracefully() -> None:
    empty = np.zeros((32, 32, 4), dtype=np.uint8)
    affine = np.diag([1.25, 1.25, 8.0, 1.0])
    result = run_aha(empty, empty, affine, case_id="EMPTY01")
    assert result["qc_status"] == "fail"
    assert len(result["rows"]) == 17
    assert result["rows"][-1]["status"] == "unavailable"
    assert all(r["thickness_ED_median_mm"] is None for r in result["rows"])
