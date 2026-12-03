"""The regional thickness statistic is a config choice: mean (default) or median."""
from __future__ import annotations

import pytest

from cmr.aha.groups import aha_group_metrics
from cmr.aha.metrics import compute_wall_thickening_pct, thickness_columns, thickness_stat_from_config


def test_default_is_mean_and_columns_follow_the_choice() -> None:
    assert thickness_stat_from_config(None) == "mean"
    assert thickness_stat_from_config({"aha": {"thickness_stat": "median"}}) == "median"
    assert thickness_columns("mean") == ("thickness_ED_mean_mm", "thickness_ES_mean_mm")
    assert thickness_columns("median") == ("thickness_ED_median_mm", "thickness_ES_median_mm")
    assert [m[0] for m in aha_group_metrics("mean")] == ["thickness_ED_mean_mm", "thickness_ES_mean_mm", "wall_thickening_pct"]


def test_invalid_statistic_is_rejected() -> None:
    with pytest.raises(ValueError, match="thickness_stat"):
        thickness_stat_from_config({"aha": {"thickness_stat": "max"}})
    with pytest.raises(ValueError):
        thickness_columns("p95")


def test_wall_thickening_formula_uses_the_given_thicknesses() -> None:
    assert compute_wall_thickening_pct(7.0, 10.5) == pytest.approx(50.0)
    assert compute_wall_thickening_pct(0.0, 10.0) is None
    assert compute_wall_thickening_pct(None, 10.0) is None
