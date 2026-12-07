"""AHA 16-segment group difference analysis versus NOR (Mann-Whitney U + BH-FDR)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

from cmr.aha.config import AHAConfig
from cmr.aha.metrics import thickness_columns, thickness_stat_from_config
from cmr.aha.metrics import SEGMENT_17_REASON, SEGMENT_LEVEL, SEGMENT_NAMES
from cmr.aha.run import run_aha
from cmr.clinical.metrics import CLASSES
from cmr.data.acdc import (
    discover_patients,
    get_phase_paths,
    load_nifti_volume,
    read_patient_group,
    read_patient_metadata,
)
from cmr.paths import PROJECT_ROOT, tracking_root
from cmr.tracking import SafeTracker, collect_environment_tags
from cmr.viz.figures import plot_group_bullseye_panel

def aha_group_metrics(thickness_stat: str = "mean") -> tuple[tuple[str, str, str], ...]:
    """Returns (column, short name, unit) for the compared AHA metrics with the chosen thickness statistic."""
    ed_col, es_col = thickness_columns(thickness_stat)
    return (
        (ed_col, "ed", "mm"),
        (es_col, "es", "mm"),
        ("wall_thickening_pct", "wt", "%"),
    )


AHA_GROUP_METRICS = aha_group_metrics("mean")


def benjamini_hochberg_fdr(p_values: Sequence[float | None]) -> list[float | None]:
    """Computes Benjamini-Hochberg FDR-adjusted q-values, keeping missing values None."""
    valid = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid)
    if m == 0:
        return out

    valid.sort(key=lambda pair: pair[1])
    raw_q = [0.0] * m
    for rank, (_, pval) in enumerate(valid, 1):
        raw_q[rank - 1] = min(1.0, pval * m / rank)

    # Enforces monotonicity from largest rank down to smallest.
    for i in range(m - 2, -1, -1):
        raw_q[i] = min(raw_q[i], raw_q[i + 1])

    for (orig_idx, _), qval in zip(valid, raw_q):
        out[orig_idx] = float(qval)
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {
                k: (
                    ""
                    if row.get(k) is None
                    or (isinstance(row.get(k), float) and not math.isfinite(row[k]))
                    else row.get(k)
                )
                for k in fieldnames
            }
            writer.writerow(clean)
    return path


def summarize_group_aha_rows(
    patient_records: Sequence[dict[str, Any]],
    *,
    reference_group: str = "NOR",
    alpha: float = 0.05,
    thickness_stat: str = "mean",
) -> dict[str, Any]:
    """Runs Mann-Whitney U + BH-FDR tests of each class versus NOR across AHA segments 1..16."""
    metrics_def = aha_group_metrics(thickness_stat)
    present_groups = [
        cls for cls in CLASSES if any(r["group"] == cls for r in patient_records)
    ]
    group_counts = {
        cls: sum(1 for r in patient_records if r["group"] == cls) for cls in present_groups
    }

    # Collects per-(group, metric, segment_id) lists of finite values.
    collected: dict[str, dict[str, dict[int, list[float]]]] = {
        cls: {metric: {seg: [] for seg in range(1, 17)} for metric, _, _ in metrics_def}
        for cls in present_groups
    }
    for rec in patient_records:
        grp = rec["group"]
        if grp not in collected:
            continue
        for row in rec["aha_rows"]:
            seg_id = int(row["segment_id"])
            if not (1 <= seg_id <= 16):
                continue
            if row.get("status") not in ("pass", "warn"):
                continue
            for metric, _, _ in metrics_def:
                val = row.get(metric)
                if val is not None and math.isfinite(float(val)):
                    collected[grp][metric][seg_id].append(float(val))

    group_summary_rows: list[dict[str, Any]] = []
    panel_medians: dict[str, dict[str, dict[int, float | None]]] = {
        short: {cls: {} for cls in present_groups} for _, short, _ in metrics_def
    }

    for cls in present_groups:
        for seg_id in range(1, 18):
            row_entry: dict[str, Any] = {
                "group": cls,
                "segment_id": seg_id,
                "segment_name": SEGMENT_NAMES[seg_id],
                "level": SEGMENT_LEVEL[seg_id],
                "status": "unavailable" if seg_id == 17 else "available",
                "reason": SEGMENT_17_REASON if seg_id == 17 else None,
            }
            for metric, short, _ in metrics_def:
                if seg_id == 17:
                    row_entry[f"{short}_n"] = 0
                    row_entry[f"{short}_median"] = None
                    row_entry[f"{short}_iqr"] = None
                    panel_medians[short][cls][17] = None
                    continue
                vals = collected[cls][metric][seg_id]
                row_entry[f"{short}_n"] = len(vals)
                if vals:
                    med = float(np.median(vals))
                    iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                    row_entry[f"{short}_median"] = med
                    row_entry[f"{short}_iqr"] = iqr
                    panel_medians[short][cls][seg_id] = med
                else:
                    row_entry[f"{short}_median"] = None
                    row_entry[f"{short}_iqr"] = None
                    panel_medians[short][cls][seg_id] = None
            group_summary_rows.append(row_entry)

    test_rows: list[dict[str, Any]] = []
    significant_by_metric: dict[str, dict[str, set[int]]] = {
        short: {cls: set() for cls in present_groups} for _, short, _ in metrics_def
    }

    for cls in present_groups:
        if cls == reference_group:
            continue
        for metric, short, unit in metrics_def:
            family_rows: list[dict[str, Any]] = []
            family_pvals: list[float | None] = []
            for seg_id in range(1, 17):
                g_vals = collected[cls][metric][seg_id]
                r_vals = collected.get(reference_group, {}).get(metric, {}).get(seg_id, [])
                med_g = float(np.median(g_vals)) if g_vals else None
                med_r = float(np.median(r_vals)) if r_vals else None
                diff = (med_g - med_r) if (med_g is not None and med_r is not None) else None
                u_stat: float | None = None
                p_val: float | None = None
                if len(g_vals) >= 1 and len(r_vals) >= 1:
                    res = stats.mannwhitneyu(g_vals, r_vals, alternative="two-sided")
                    u_stat = float(res.statistic)
                    p_val = float(res.pvalue)
                family_pvals.append(p_val)
                family_rows.append(
                    {
                        "group": cls,
                        "reference_group": reference_group,
                        "metric": metric,
                        "metric_short": short,
                        "unit": unit,
                        "segment_id": seg_id,
                        "segment_name": SEGMENT_NAMES[seg_id],
                        "level": SEGMENT_LEVEL[seg_id],
                        "n_group": len(g_vals),
                        "n_reference": len(r_vals),
                        "median_group": med_g,
                        "median_reference": med_r,
                        "median_diff": diff,
                        "u_statistic": u_stat,
                        "p_value": p_val,
                    }
                )
            q_vals = benjamini_hochberg_fdr(family_pvals)
            for row, qval in zip(family_rows, q_vals):
                row["q_value_bh"] = qval
                sig = bool(qval is not None and qval < alpha)
                row["significant_fdr05"] = sig
                if sig:
                    significant_by_metric[short][cls].add(int(row["segment_id"]))
                test_rows.append(row)

    return {
        "reference_group": reference_group,
        "alpha": alpha,
        "groups": present_groups,
        "group_counts": group_counts,
        "group_summary_rows": group_summary_rows,
        "test_rows": test_rows,
        "panel_medians": panel_medians,
        "significant_by_metric": significant_by_metric,
    }


def analyze_aha_groups(
    acdc_dir: Path | str,
    *,
    out_dir: Path | str,
    split: str = "training",
    patients: list[str] | None = None,
    config: dict[str, Any] | None = None,
    track: bool = True,
    tracking_uri: str | None = None,
    experiment_name: str = "cmr-group-analysis",
) -> dict[str, Any]:
    """Computes AHA 16-segment group differences vs NOR on an ACDC split (default: training)."""
    cohorts = discover_patients(acdc_dir, splits=(split,))
    patient_dirs = cohorts.get(split, [])
    if patients is not None:
        wanted = set(patients)
        patient_dirs = [p for p in patient_dirs if p.name in wanted]
    if not patient_dirs:
        raise ValueError(f"No patients found in {Path(acdc_dir) / split}")

    aha_dict = (config or {}).get("aha", {})
    aha_cfg = AHAConfig(
        min_lv_area_mm2=float(aha_dict.get("min_lv_area_mm2", 25.0)),
        min_myo_area_mm2=float(aha_dict.get("min_myo_area_mm2", 25.0)),
        min_myo_enclosure_ratio=float(aha_dict.get("min_myo_enclosure_ratio", 0.80)),
        rvip_max_contact_distance_mm=float(aha_dict.get("rvip_max_contact_distance_mm", 3.0)),
        rvip_min_confidence=float(aha_dict.get("rvip_min_confidence", 0.60)),
        rvip_max_inter_slice_angle_jump_deg=float(
            aha_dict.get("rvip_max_inter_slice_angle_jump_deg", 35.0)
        ),
        rvip_smoothing_radius=int(aha_dict.get("rvip_smoothing_radius", 1)),
        apical_max=float(aha_dict.get("apical_max", 1.0 / 3.0)),
        mid_max=float(aha_dict.get("mid_max", 2.0 / 3.0)),
        min_segment_samples=int(aha_dict.get("min_segment_samples", 3)),
    )
    step_mm = float(aha_dict.get("laplace_step_mm", 0.1))
    max_length_mm = float(aha_dict.get("laplace_max_length_mm", 50.0))

    records: list[dict[str, Any]] = []
    for pdir in patient_dirs:
        meta = read_patient_metadata(pdir)
        group = read_patient_group(pdir)
        if group is None:
            continue
        paths = get_phase_paths(pdir, meta)
        if paths["ed_mask"] is None or paths["es_mask"] is None:
            continue
        ed_gt = load_nifti_volume(paths["ed_mask"], is_mask=True)
        es_gt = load_nifti_volume(paths["es_mask"], is_mask=True)
        aha_res = run_aha(
            ed_gt.data,
            es_gt.data,
            ed_gt.affine,
            case_id=meta.patient_id,
            source="gt",
            config=aha_cfg,
            step_mm=step_mm,
            max_length_mm=max_length_mm,
        )
        records.append(
            {
                "case_id": meta.patient_id,
                "group": group,
                "aha_qc": aha_res["qc_status"],
                "aha_rows": aha_res["rows"],
            }
        )

    analysis = summarize_group_aha_rows(records, thickness_stat=thickness_stat_from_config(config))
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    summary_fields = [
        "group",
        "segment_id",
        "segment_name",
        "level",
        "status",
        "reason",
        "ed_n",
        "ed_median",
        "ed_iqr",
        "es_n",
        "es_median",
        "es_iqr",
        "wt_n",
        "wt_median",
        "wt_iqr",
    ]
    _write_csv(dest / "aha_group_summary.csv", summary_fields, analysis["group_summary_rows"])

    test_fields = [
        "group",
        "reference_group",
        "metric",
        "metric_short",
        "unit",
        "segment_id",
        "segment_name",
        "level",
        "n_group",
        "n_reference",
        "median_group",
        "median_reference",
        "median_diff",
        "u_statistic",
        "p_value",
        "q_value_bh",
        "significant_fdr05",
    ]
    _write_csv(dest / "aha_vs_nor_tests.csv", test_fields, analysis["test_rows"])

    panel_paths: dict[str, str] = {}
    panel_titles = {
        "ed": ("AHA Group Median ED Thickness (mm)", "mm"),
        "es": ("AHA Group Median ES Thickness (mm)", "mm"),
        "wt": ("AHA Group Median Wall Thickening (%)", "%"),
    }
    for short, (ptitle, unit) in panel_titles.items():
        p = plot_group_bullseye_panel(
            analysis["panel_medians"][short],
            dest / f"bullseye_panel_{short}.png",
            title=f"{ptitle} [{split}]",
            unit=unit,
            significant_segments=analysis["significant_by_metric"][short],
            group_counts=analysis["group_counts"],
        )
        panel_paths[short] = str(p)

    sig_counts = {
        short: {
            grp: sorted(segs)
            for grp, segs in grp_map.items()
            if grp != "NOR"
        }
        for short, grp_map in analysis["significant_by_metric"].items()
    }
    summary = {
        "split": split,
        "n_patients": len(records),
        "group_counts": analysis["group_counts"],
        "reference_group": "NOR",
        "segment_17_status": "unavailable",
        "significant_segments_fdr05": sig_counts,
        "panels": panel_paths,
        "out_dir": str(dest),
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if track:
        env_tags = collect_environment_tags(repo_root=PROJECT_ROOT, config=config)
        with SafeTracker(
            experiment_name,
            run_name=f"analyze-groups-{split}",
            tracking_uri=tracking_uri,
            local_root=tracking_root(),
            tags={**env_tags, "cmr.command": "analyze-groups", "cmr.split": split},
            tag_prefix="cmr",
            enabled=True,
        ) as tracker:
            tracker.log_params({"split": split, "n_patients": len(records)})
            tracker.log_metrics(
                {
                    "n_patients": len(records),
                    **{
                        f"n_significant_{short}": sum(len(s) for s in gmap.values())
                        for short, gmap in sig_counts.items()
                    },
                }
            )
            tracker.log_artifacts(dest)

    return summary
