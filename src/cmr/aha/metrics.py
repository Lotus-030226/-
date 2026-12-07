"""AHA 16-segment thickness aggregation and systolic wall thickening (WT)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .models import SliceReference

SEGMENT_NAMES = {
    1: "basal_anterior",
    2: "basal_anteroseptal",
    3: "basal_inferoseptal",
    4: "basal_inferior",
    5: "basal_inferolateral",
    6: "basal_anterolateral",
    7: "mid_anterior",
    8: "mid_anteroseptal",
    9: "mid_inferoseptal",
    10: "mid_inferior",
    11: "mid_inferolateral",
    12: "mid_anterolateral",
    13: "apical_anterior",
    14: "apical_septal",
    15: "apical_inferior",
    16: "apical_lateral",
    17: "apical_cap",
}

SEGMENT_LEVEL = {
    **{i: "basal" for i in range(1, 7)},
    **{i: "mid" for i in range(7, 13)},
    **{i: "apical" for i in range(13, 17)},
    17: "apical_cap",
}

SEGMENT_17_REASON = "true_apical_cap_not_verifiable_from_acdc_sax"


def _slice_weights(references: list[SliceReference]) -> dict[int, float]:
    ordered = sorted(references, key=lambda r: r.position_mm)
    if len(ordered) == 1:
        return {ordered[0].k: 1.0}
    positions = np.array([r.position_mm for r in ordered])
    weights = np.empty(len(positions))
    weights[0] = abs(positions[1] - positions[0]) / 2.0
    weights[-1] = abs(positions[-1] - positions[-2]) / 2.0
    if len(positions) > 2:
        weights[1:-1] = abs(positions[2:] - positions[:-2]) / 2.0
    return {r.k: float(max(w, 1e-6)) for r, w in zip(ordered, weights)}


def _weighted(values: list[float], weights: list[float]) -> float:
    return float(np.average(np.asarray(values, dtype=float), weights=np.asarray(weights, dtype=float)))


def aggregate_phase(
    labels: np.ndarray,
    thickness: np.ndarray,
    references: list[SliceReference],
    min_samples: int = 3,
) -> dict[int, dict[str, Any] | None]:
    """Computes slice-level thickness stats, then aggregates by physical slice-interval weight."""
    weights = _slice_weights(references)
    result: dict[int, dict[str, Any] | None] = {}

    for segment_id in range(1, 17):
        level = SEGMENT_LEVEL[segment_id]
        slice_stats = []
        possible_weight = 0.0

        for ref in references:
            if ref.level != level:
                continue
            w = weights[ref.k]
            possible_weight += w
            seg_mask = labels[:, :, ref.k] == segment_id
            values = thickness[:, :, ref.k][seg_mask]
            values = values[np.isfinite(values)]
            if len(values) < min_samples:
                continue
            slice_stats.append(
                (
                    w,
                    float(np.mean(values)),
                    float(np.median(values)),
                    float(np.percentile(values, 95)),
                    float(np.max(values)),
                    int(len(values)),
                )
            )

        if not slice_stats:
            result[segment_id] = None
            continue

        ws = [x[0] for x in slice_stats]
        result[segment_id] = {
            "mean_mm": _weighted([x[1] for x in slice_stats], ws),
            "median_mm": _weighted([x[2] for x in slice_stats], ws),
            "p95_mm": _weighted([x[3] for x in slice_stats], ws),
            "max_mm": max(x[4] for x in slice_stats),
            "valid_slice_count": len(slice_stats),
            "valid_sample_count": sum(x[5] for x in slice_stats),
            "coverage_ratio": float(sum(ws) / possible_weight) if possible_weight > 0 else 0.0,
        }

    result[17] = None
    return result



THICKNESS_STATS = ("mean", "median")


def thickness_stat_from_config(config: dict | None) -> str:
    """Returns the regional thickness statistic ("mean" or "median") set in config.aha.thickness_stat."""
    stat = str(((config or {}).get("aha") or {}).get("thickness_stat", "mean")).lower()
    if stat not in THICKNESS_STATS:
        raise ValueError(f"aha.thickness_stat must be one of {THICKNESS_STATS}, got {stat!r}")
    return stat


def thickness_columns(stat: str = "mean") -> tuple[str, str]:
    """Returns the ED and ES thickness column names for a statistic."""
    if stat not in THICKNESS_STATS:
        raise ValueError(f"thickness statistic must be one of {THICKNESS_STATS}, got {stat!r}")
    return f"thickness_ED_{stat}_mm", f"thickness_ES_{stat}_mm"


def compute_wall_thickening_pct(
    ed_thickness_mm: float | None,
    es_thickness_mm: float | None,
) -> float | None:
    """Computes systolic LV wall thickening WT (%) = (ES - ED) / ED * 100 (not strain)."""
    if ed_thickness_mm is None or es_thickness_mm is None:
        return None
    ed = float(ed_thickness_mm)
    es = float(es_thickness_mm)
    if not np.isfinite(ed) or not np.isfinite(es) or ed <= 0.0:
        return None
    return float((es - ed) / ed * 100.0)


def combine_metrics(
    case_id: str,
    ed: dict[int, dict[str, Any] | None],
    es: dict[int, dict[str, Any] | None],
    *,
    source: str = "prediction",
) -> list[dict[str, Any]]:
    """Combines ED and ES regional metrics into 17 AHA rows (segment 17 stays unavailable)."""
    rows: list[dict[str, Any]] = []
    for segment_id in range(1, 18):
        ed_val = ed.get(segment_id)
        es_val = es.get(segment_id)

        if segment_id == 17:
            status = "unavailable"
            reason: str | None = SEGMENT_17_REASON
        elif (
            ed_val is None
            or es_val is None
            or not np.isfinite(ed_val["mean_mm"])
            or not np.isfinite(es_val["mean_mm"])
            or ed_val["mean_mm"] <= 0
            or es_val["mean_mm"] <= 0
        ):
            status = "unavailable"
            reason = "insufficient_valid_ED_ES_thickness_samples"
        else:
            status = "pass"
            reason = None

        wt = None
        if status == "pass" and ed_val is not None and es_val is not None:
            wt = compute_wall_thickening_pct(
                ed_thickness_mm=ed_val["mean_mm"],
                es_thickness_mm=es_val["mean_mm"],
            )

        rows.append(
            {
                "case_id": case_id,
                "segmentation_source": source,
                "segment_id": segment_id,
                "segment_name": SEGMENT_NAMES[segment_id],
                "level": SEGMENT_LEVEL[segment_id],
                "status": status,
                "reason": reason,
                "thickness_ED_mean_mm": None if ed_val is None else ed_val["mean_mm"],
                "thickness_ED_median_mm": None if ed_val is None else ed_val["median_mm"],
                "thickness_ED_p95_mm": None if ed_val is None else ed_val["p95_mm"],
                "thickness_ED_max_mm": None if ed_val is None else ed_val["max_mm"],
                "thickness_ES_mean_mm": None if es_val is None else es_val["mean_mm"],
                "thickness_ES_median_mm": None if es_val is None else es_val["median_mm"],
                "thickness_ES_p95_mm": None if es_val is None else es_val["p95_mm"],
                "thickness_ES_max_mm": None if es_val is None else es_val["max_mm"],
                "wall_thickening_pct": wt,
                "valid_slice_count": (
                    0
                    if (ed_val is None or es_val is None)
                    else min(ed_val["valid_slice_count"], es_val["valid_slice_count"])
                ),
                "valid_sample_count": (
                    0
                    if (ed_val is None or es_val is None)
                    else min(ed_val["valid_sample_count"], es_val["valid_sample_count"])
                ),
                "coverage_ratio": (
                    0.0
                    if (ed_val is None or es_val is None)
                    else min(ed_val["coverage_ratio"], es_val["coverage_ratio"])
                ),
            }
        )
    return rows
