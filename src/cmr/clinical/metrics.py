"""Global physical-space CMR metrics, BSA (Mosteller), G11 features, and regional summaries."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

CLASSES = ("NOR", "MINF", "DCM", "HCM", "RV")
MYOCARDIAL_DENSITY_G_ML = 1.05

G11_FEATURES = (
    "lv_edvi_ml_m2",
    "lv_esvi_ml_m2",
    "lv_ef_pct",
    "rv_edvi_ml_m2",
    "rv_esvi_ml_m2",
    "rv_ef_pct",
    "lv_mass_index_g_m2",
    "rv_lv_ed_ratio",
    "rv_lv_es_ratio",
    "myo_lv_ed_ratio",
    "myo_lv_es_ratio",
)

REGIONAL_FEATURES = (
    "ed_segment_median_mm",
    "ed_local_max_mm",
    "ed_local_p95_mm",
    "ed_segment_iqr_mm",
    "wt_segment_median_pct",
    "wt_segment_iqr_pp",
    "wt_segment_min_pct",
)

GLOBAL_FEATURES = (
    "height_cm",
    "weight_kg",
    "bsa_m2",
    "lv_edv_ml",
    "lv_esv_ml",
    "lv_sv_ml",
    "lv_ef_pct",
    "lv_edvi_ml_m2",
    "lv_esvi_ml_m2",
    "rv_edv_ml",
    "rv_esv_ml",
    "rv_sv_ml",
    "rv_ef_pct",
    "rv_edvi_ml_m2",
    "rv_esvi_ml_m2",
    "lv_myo_ed_volume_ml",
    "lv_myo_es_volume_ml",
    "lv_mass_ed_g",
    "lv_mass_index_g_m2",
    "rv_lv_ed_ratio",
    "rv_lv_es_ratio",
    "myo_lv_ed_ratio",
    "myo_lv_es_ratio",
)

ALL_FEATURES = GLOBAL_FEATURES + REGIONAL_FEATURES

UNITS: dict[str, str] = {
    name: (
        "mL/m2"
        if name.endswith("_ml_m2")
        else "g/m2"
        if name.endswith("_g_m2")
        else "mL"
        if name.endswith("_ml")
        else "g"
        if name.endswith("_g")
        else "mm"
        if name.endswith("_mm")
        else "%"
        if name.endswith("_pct")
        else "pp"
        if name.endswith("_pp")
        else "cm"
        if name.endswith("_cm")
        else "kg"
        if name.endswith("_kg")
        else "m2"
        if name == "bsa_m2"
        else "1"
    )
    for name in ALL_FEATURES
}


def measurement(
    value: float | int | None,
    unit: str,
    method: str,
    status: str = "pass",
    reason: str | None = None,
) -> dict[str, Any]:
    """Builds a structured measurement record. Missing metrics stay None, never zero."""
    if value is not None and (isinstance(value, bool) or not math.isfinite(float(value))):
        value, status, reason = None, "unavailable", "nonfinite_or_invalid_value"
    if value is None and status in ("pass", "warn"):
        status, reason = "unavailable", reason or "missing_input"
    return {
        "value": None if value is None else float(value),
        "unit": unit,
        "method": method,
        "status": status,
        "reason": reason,
    }


def compute_bsa_mosteller(height_cm: float | None, weight_kg: float | None) -> float | None:
    """Computes body surface area (m^2) using the Mosteller formula."""
    if height_cm is None or weight_kg is None:
        return None
    if not (math.isfinite(height_cm) and math.isfinite(weight_kg)):
        return None
    if height_cm <= 0 or weight_kg <= 0:
        return None
    return math.sqrt(height_cm * weight_kg / 3600.0)


def measure_global(
    ed_mask: np.ndarray,
    es_mask: np.ndarray,
    affine: np.ndarray,
    *,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    coverage_complete: bool = False,
) -> dict[str, dict[str, Any]]:
    """Computes global biventricular volumes, EF, LV mass (1.05 g/mL), BSA, and G11 features."""
    ed = np.asarray(ed_mask)
    es = np.asarray(es_mask)
    aff = np.asarray(affine, dtype=float)
    if (
        ed.ndim != 3
        or ed.shape != es.shape
        or not np.isin(ed, [0, 1, 2, 3]).all()
        or not np.isin(es, [0, 1, 2, 3]).all()
    ):
        raise ValueError("Masks must be paired 3D ACDC labels {0, 1, 2, 3} on the same grid")
    if aff.shape != (4, 4) or not np.isfinite(aff).all() or not np.allclose(aff[3], [0, 0, 0, 1]):
        raise ValueError("Valid 4x4 physical mm affine is required")

    vv = abs(float(np.linalg.det(aff[:3, :3])))
    if vv <= 0.0 or not math.isfinite(vv):
        raise ValueError("Singular or invalid physical voxel grid")

    out: dict[str, dict[str, Any]] = {}

    def put(
        name: str,
        value: float | None,
        method: str,
        status: str = "pass",
        reason: str | None = None,
    ) -> None:
        out[name] = measurement(value, UNITS[name], method, status, reason)

    def put_ratio(name: str, num_key: str, den_key: str) -> None:
        n = out[num_key]["value"]
        d = out[den_key]["value"]
        val = n / d if n is not None and d is not None and d > 0 else None
        put(name, val, "volume_ratio", reason="missing_or_zero_denominator" if val is None else None)

    for name, val, lo, hi in (("height_cm", height_cm, 50.0, 250.0), ("weight_kg", weight_kg, 5.0, 400.0)):
        if val is not None and (not math.isfinite(val) or not lo <= val <= hi):
            raise ValueError(f"Implausible {name}: {val}")
        put(name, val, "metadata")

    bsa = compute_bsa_mosteller(height_cm, weight_kg)
    put("bsa_m2", bsa, "mosteller_v1")

    for prefix, label in (("lv", 3), ("rv", 1), ("lv_myo", 2)):
        for phase, mask in (("ed", ed), ("es", es)):
            name = f"{prefix}_{phase}v_ml" if prefix != "lv_myo" else f"lv_myo_{phase}_volume_ml"
            count = int(np.count_nonzero(mask == label))
            put(
                name,
                count * vv / 1000.0 if count > 0 else None,
                "affine_determinant_voxel_count",
                "pass" if coverage_complete else "warn",
                "incomplete_coverage" if (not coverage_complete and count > 0) else ("empty_structure" if count == 0 else None),
            )

    for chamber in ("lv", "rv"):
        edv = out[f"{chamber}_edv_ml"]["value"]
        esv = out[f"{chamber}_esv_ml"]["value"]
        valid = edv is not None and esv is not None and edv > 0 and 0 <= esv <= edv
        sv = edv - esv if valid else None
        ef = (edv - esv) / edv * 100.0 if valid else None
        put(
            f"{chamber}_sv_ml",
            sv,
            "dataset_shared_ED_ES",
            "pass" if valid else "fail",
            None if valid else "invalid_or_missing_ED_ES",
        )
        put(
            f"{chamber}_ef_pct",
            ef,
            "dataset_shared_ED_ES",
            "pass" if valid else "fail",
            None if valid else "invalid_or_missing_ED_ES",
        )
        for phase in ("ed", "es"):
            raw = out[f"{chamber}_{phase}v_ml"]["value"]
            put(
                f"{chamber}_{phase}vi_ml_m2",
                raw / bsa if raw is not None and bsa else None,
                "volume_divided_by_BSA",
            )

    myo_ed = out["lv_myo_ed_volume_ml"]["value"]
    put(
        "lv_mass_ed_g",
        myo_ed * MYOCARDIAL_DENSITY_G_ML if myo_ed is not None else None,
        "myocardial_density_1.05_g_ml",
    )
    put(
        "lv_mass_index_g_m2",
        myo_ed * MYOCARDIAL_DENSITY_G_ML / bsa if myo_ed is not None and bsa else None,
        "mass_divided_by_BSA",
    )

    for phase in ("ed", "es"):
        put_ratio(f"rv_lv_{phase}_ratio", f"rv_{phase}v_ml", f"lv_{phase}v_ml")
        put_ratio(f"myo_lv_{phase}_ratio", f"lv_myo_{phase}_volume_ml", f"lv_{phase}v_ml")

    if not coverage_complete:
        for item in out.values():
            if (
                item["value"] is not None
                and item["status"] == "pass"
                and item["method"] not in ("metadata", "mosteller_v1")
            ):
                item["status"] = "warn"
                item["reason"] = "incomplete_coverage"

    return out


def valid_aha_regions(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Returns valid AHA segments 1..16 with finite values for key."""
    return [
        r
        for r in rows
        if 1 <= int(r["segment_id"]) <= 16
        and r.get("status") in ("pass", "warn")
        and (r.get("coverage_ratio", r.get("coverage")) or 0) > 0
        and r.get(key) is not None
        and math.isfinite(float(r[key]))
    ]


def summarize_regional(
    rows: list[dict[str, Any]],
    local_ed_samples: list[float] | np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Summarizes AHA 1..16 thickness and wall thickening into scalar regional features."""
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, value: float | None, method: str, reason: str | None = None) -> None:
        out[name] = measurement(value, UNITS[name], method, reason=reason)

    ed_key = "thickness_ED_median_mm" if any("thickness_ED_median_mm" in r for r in rows) else "ed_median_mm"
    wt_key = "wall_thickening_pct" if any("wall_thickening_pct" in r for r in rows) else "wt_pct"

    ed_vals = [float(r[ed_key]) for r in valid_aha_regions(rows, ed_key)]
    wt_rows = valid_aha_regions(rows, wt_key)
    wt_vals = [float(r[wt_key]) for r in wt_rows]

    def _iqr(vals: list[float]) -> float:
        return float(np.percentile(vals, 75) - np.percentile(vals, 25))

    for name, vals, fn in (
        ("ed_segment_median_mm", ed_vals, np.median),
        ("ed_segment_iqr_mm", ed_vals, _iqr),
        ("wt_segment_median_pct", wt_vals, np.median),
        ("wt_segment_iqr_pp", wt_vals, _iqr),
        ("wt_segment_min_pct", wt_vals, np.min),
    ):
        put(name, float(fn(vals)) if vals else None, "equal_segment_weight")

    if wt_rows:
        out["wt_segment_min_pct"]["source_segment_id"] = int(
            min(wt_rows, key=lambda r: float(r[wt_key]))["segment_id"]
        )

    if local_ed_samples is not None:
        arr = np.asarray(local_ed_samples, dtype=float)
        if arr.ndim != 1 or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError("Local ED thickness samples must be positive finite 1D values")
    else:
        arr = np.array([], dtype=float)

    put("ed_local_max_mm", float(np.max(arr)) if len(arr) else None, "laplace_2d_local_samples")
    put(
        "ed_local_p95_mm",
        None,
        "weighted_inverted_cdf_p95",
        "missing_frozen_physical_weights",
    )
    return out


def extract_g11_values(features: dict[str, dict[str, Any]]) -> np.ndarray:
    """Extracts the 11 G11 numeric features as a 1D float64 array."""
    values: list[float] = []
    for name in G11_FEATURES:
        entry = features.get(name, {})
        val = entry.get("value") if isinstance(entry, dict) else entry
        if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"Missing or non-finite G11 feature: {name}")
        values.append(float(val))
    return np.asarray(values, dtype=np.float64)


def feature_values_dict(features: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    """Returns a flat mapping from feature name to scalar value (or None)."""
    return {name: entry.get("value") for name, entry in features.items()}


def paired_metric_errors(
    gt_cases: dict[str, dict[str, float | None]],
    pred_cases: dict[str, dict[str, float | None]],
    metric_names: tuple[str, ...] | list[str],
) -> dict[str, dict[str, Any]]:
    """Computes paired MAE, bias, and descriptive 95% LoA (prediction minus GT)."""
    case_ids = sorted(set(gt_cases) | set(pred_cases))
    summary: dict[str, dict[str, Any]] = {}
    for metric in metric_names:
        pairs: list[dict[str, Any]] = []
        mismatch = 0
        both_missing = 0
        for cid in case_ids:
            gv = gt_cases.get(cid, {}).get(metric)
            pv = pred_cases.get(cid, {}).get(metric)
            if gv is None and pv is None:
                both_missing += 1
            elif gv is None or pv is None:
                mismatch += 1
            else:
                pairs.append(
                    {
                        "case_id": cid,
                        "gt": float(gv),
                        "prediction": float(pv),
                        "signed_error": float(pv) - float(gv),
                    }
                )
        errs = np.array([p["signed_error"] for p in pairs], dtype=float)
        gts = np.array([p["gt"] for p in pairs], dtype=float)
        preds = np.array([p["prediction"] for p in pairs], dtype=float)
        bias = float(np.mean(errs)) if len(errs) else None
        mae = float(np.mean(np.abs(errs))) if len(errs) else None
        sd = float(np.std(errs, ddof=1)) if len(errs) > 1 else None
        pearson_r: float | None = None
        pearson_p: float | None = None
        if len(pairs) >= 2 and float(np.std(gts)) > 0.0 and float(np.std(preds)) > 0.0:
            r_val, p_val = stats.pearsonr(gts, preds)
            if math.isfinite(float(r_val)):
                pearson_r = float(r_val)
            if math.isfinite(float(p_val)):
                pearson_p = float(p_val)
        summary[metric] = {
            "unit": UNITS.get(metric, ""),
            "error_unit": "pp" if UNITS.get(metric) == "%" else UNITS.get(metric, ""),
            "paired_n": len(errs),
            "all_attempted": len(case_ids),
            "unavailable_mismatch": mismatch,
            "both_unavailable": both_missing,
            "mae": mae,
            "bias": bias,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "loa95": [bias - 1.96 * sd, bias + 1.96 * sd] if (bias is not None and sd is not None) else None,
            "patient_errors": pairs,
        }
    return summary
