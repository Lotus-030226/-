"""Unit tests for cmr.disease.classifier (G11, 5x3 nested CV, LR vs RF, joblib)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cmr.clinical.metrics import CLASSES, G11_FEATURES
from cmr.disease.classifier import (
    load_classifier,
    nested_cv_fit,
    save_classifier,
)


def _synthetic_g11_cohort(per_class: int = 10, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    centers = {
        "NOR": [75, 28, 63, 80, 32, 60, 65, 1.05, 1.15, 0.85, 2.2],
        "MINF": [105, 68, 35, 85, 36, 58, 72, 0.80, 0.55, 0.65, 1.0],
        "DCM": [145, 105, 28, 110, 60, 45, 80, 0.76, 0.57, 0.52, 0.72],
        "HCM": [70, 22, 69, 75, 28, 63, 135, 1.07, 1.27, 1.85, 5.8],
        "RV": [82, 34, 58, 150, 98, 35, 70, 1.82, 2.88, 0.80, 1.9],
    }
    records = []
    idx = 0
    for label in CLASSES:
        mean_vec = np.array(centers[label], dtype=float)
        for _ in range(per_class):
            idx += 1
            sample = mean_vec + rng.normal(0.0, np.maximum(0.05 * mean_vec, 0.05))
            feats = {
                name: {"value": float(val), "status": "pass"}
                for name, val in zip(G11_FEATURES, sample)
            }
            records.append(
                {
                    "case_id": f"SYN_{idx:03d}",
                    "features": feats,
                    "label": label,
                    "qc_status": "pass",
                }
            )
    return records


def test_nested_cv_fit_save_load_and_review_only_policy(tmp_path: Path) -> None:
    records = _synthetic_g11_cohort(per_class=10, seed=42)
    clf, report = nested_cv_fit(records, outer_folds=5, inner_folds=3, seed=42)

    assert report["selected_kind"] in ("lr", "rf")
    assert report["oof_evaluation"]["all_attempted"] == 50
    assert report["oof_evaluation"]["accuracy"] > 0.85

    artifact = save_classifier(clf, tmp_path / "classifier.joblib")
    loaded = load_classifier(artifact)

    pred = loaded.predict_one(records[0]["features"], qc_status="pass", case_id="SYN_001")
    assert pred["decision_status"] == "review_required"
    assert pred["predicted_label"] is None
    assert pred["top_candidate"] in CLASSES
    assert abs(sum(pred["class_scores"].values()) - 1.0) < 1e-6

    # Missing G11 feature must yield insufficient_data, never zero-fill.
    incomplete = dict(records[0]["features"])
    incomplete["lv_ef_pct"] = {"value": None, "status": "unavailable"}
    pred_missing = loaded.predict_one(incomplete, qc_status="pass", case_id="SYN_MISS")
    assert pred_missing["decision_status"] == "insufficient_data"
    assert pred_missing["top_candidate"] is None
    assert pred_missing["class_scores"] == {}
