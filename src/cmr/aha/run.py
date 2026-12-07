"""Slim AHA entry point returning segment tables and QC in memory (no files written)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .aha import build_ed_reference, label_phase
from .config import AHAConfig
from .metrics import SEGMENT_17_REASON, SEGMENT_LEVEL, SEGMENT_NAMES, aggregate_phase, combine_metrics
from .models import QCEvent, SliceReference
from .thickness import laplace_2d_thickness


def unavailable_aha_rows(
    case_id: str,
    reason: str,
    *,
    source: str = "prediction",
    status: str = "unavailable",
) -> list[dict[str, Any]]:
    """Builds 17 empty AHA rows; segment 17 always stays unavailable."""
    rows: list[dict[str, Any]] = []
    for seg_id in range(1, 18):
        rows.append(
            {
                "case_id": case_id,
                "segmentation_source": source,
                "segment_id": seg_id,
                "segment_name": SEGMENT_NAMES[seg_id],
                "level": SEGMENT_LEVEL[seg_id],
                "status": "unavailable" if seg_id == 17 else status,
                "reason": SEGMENT_17_REASON if seg_id == 17 else reason,
                "thickness_ED_mean_mm": None,
                "thickness_ED_median_mm": None,
                "thickness_ED_p95_mm": None,
                "thickness_ED_max_mm": None,
                "thickness_ES_mean_mm": None,
                "thickness_ES_median_mm": None,
                "thickness_ES_p95_mm": None,
                "thickness_ES_max_mm": None,
                "wall_thickening_pct": None,
                "valid_slice_count": 0,
                "valid_sample_count": 0,
                "coverage_ratio": 0.0,
            }
        )
    return rows


def _laplace_phase_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"pass": 0, "warn": 0, "fail": 0, "unavailable": 0}
    for item in items:
        st = item.get("status")
        if st in counts:
            counts[st] += 1
    return counts


def _determine_case_status(
    rows: list[dict[str, Any]],
    qc_events: list[QCEvent],
    ed_laplace: list[dict[str, Any]],
    es_laplace: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    ed_counts = _laplace_phase_counts(ed_laplace)
    es_counts = _laplace_phase_counts(es_laplace)
    qc_fail = sum(1 for e in qc_events if e.severity.lower() == "fail")
    qc_warn = sum(1 for e in qc_events if e.severity.lower() == "warn")
    available_segments = sum(1 for r in rows if r["segment_id"] <= 16 and r["status"] == "pass")

    summary = {
        "qc_fail_count": qc_fail,
        "qc_warn_count": qc_warn,
        "segment_available_count": available_segments,
        "laplace_ed": ed_counts,
        "laplace_es": es_counts,
    }

    if ed_counts["fail"] > 0 or es_counts["fail"] > 0 or available_segments < 16:
        return "fail", summary
    if (
        qc_fail > 0
        or qc_warn > 0
        or ed_counts["warn"] > 0
        or es_counts["warn"] > 0
        or ed_counts["unavailable"] > 0
        or es_counts["unavailable"] > 0
    ):
        return "warn", summary
    return "pass", summary


def run_aha(
    ed_mask: np.ndarray,
    es_mask: np.ndarray,
    affine: np.ndarray,
    *,
    case_id: str = "",
    source: str = "prediction",
    config: AHAConfig | None = None,
    step_mm: float = 0.1,
    max_length_mm: float = 50.0,
) -> dict[str, Any]:
    """Runs AHA 16-segment mapping and 2D Laplace thickness; returns tables and QC."""
    cfg = config or AHAConfig()
    ed_arr = np.asarray(ed_mask)
    es_arr = np.asarray(es_mask)
    aff = np.asarray(affine, dtype=float)
    if ed_arr.shape != es_arr.shape or ed_arr.ndim != 3:
        raise ValueError("ED and ES masks must have matching 3D shapes")

    try:
        references, qc_events = build_ed_reference(ed_arr, aff, cfg)
    except (RuntimeError, ValueError) as exc:
        return {
            "rows": unavailable_aha_rows(case_id, f"aha_reference_failed: {exc}", source=source, status="fail"),
            "qc_status": "fail",
            "qc_summary": {"reason": str(exc)},
            "qc_events": [
                QCEvent("AHA_REFERENCE_FAILED", "fail", "ED", "case", str(exc)).to_dict()
            ],
            "references": [],
            "ed_labels": np.zeros(ed_arr.shape, dtype=np.int16),
            "es_labels": np.zeros(es_arr.shape, dtype=np.int16),
            "ed_thickness": np.full(ed_arr.shape, np.nan, dtype=np.float32),
            "es_thickness": np.full(es_arr.shape, np.nan, dtype=np.float32),
            "local_ed_samples": None,
        }

    ed_labels, ed_qc = label_phase(ed_arr, aff, references, "ED")
    es_labels, es_qc = label_phase(es_arr, aff, references, "ES")
    qc_events.extend(ed_qc)
    qc_events.extend(es_qc)

    ed_thickness, ed_laplace_info = laplace_2d_thickness(
        ed_arr, aff, references, step_mm=step_mm, max_length_mm=max_length_mm
    )
    es_thickness, es_laplace_info = laplace_2d_thickness(
        es_arr, aff, references, step_mm=step_mm, max_length_mm=max_length_mm
    )

    ed_agg = aggregate_phase(ed_labels, ed_thickness, references, cfg.min_segment_samples)
    es_agg = aggregate_phase(es_labels, es_thickness, references, cfg.min_segment_samples)
    rows = combine_metrics(case_id, ed_agg, es_agg, source=source)

    case_status, qc_summary = _determine_case_status(
        rows, qc_events, ed_laplace_info, es_laplace_info
    )

    for row in rows:
        if row["segment_id"] == 17:
            continue
        if case_status == "fail":
            row["status"] = "fail"
            row["reason"] = "case_AHA_QC_failed"
            for key in (
                "thickness_ED_mean_mm",
                "thickness_ED_median_mm",
                "thickness_ED_p95_mm",
                "thickness_ED_max_mm",
                "thickness_ES_mean_mm",
                "thickness_ES_median_mm",
                "thickness_ES_p95_mm",
                "thickness_ES_max_mm",
                "wall_thickening_pct",
            ):
                row[key] = None
        elif case_status == "warn" and row["status"] == "pass":
            row["status"] = "warn"
            row["reason"] = "case_AHA_QC_warning"

    keep = (ed_labels >= 1) & (ed_labels <= 16) & np.isfinite(ed_thickness) & (ed_thickness > 0)
    local_ed_samples = (
        ed_thickness[keep].astype(float).tolist()
        if case_status in ("pass", "warn") and keep.any()
        else None
    )

    return {
        "rows": rows,
        "qc_status": case_status,
        "qc_summary": qc_summary,
        "qc_events": [e.to_dict() for e in qc_events],
        "references": references,
        "ed_labels": ed_labels,
        "es_labels": es_labels,
        "ed_thickness": ed_thickness,
        "es_thickness": es_thickness,
        "local_ed_samples": local_ed_samples,
    }
