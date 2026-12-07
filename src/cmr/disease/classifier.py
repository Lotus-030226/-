"""G11 cardiac disease candidate classifier (5x3 nested CV, LR vs RF, joblib).

Outputs are research candidates for review, never clinical diagnoses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cmr.clinical.metrics import CLASSES, G11_FEATURES, extract_g11_values
from cmr.data.acdc import canonical_label

LIMITATIONS = (
    "Research classification candidate, not a clinical diagnosis.",
    "RV denotes abnormal right ventricle, not confirmed ARVC.",
    "No myocardial scar, strain, or infarct territory is inferred.",
)

DEFAULT_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"kind": "lr", "params": {"C": 1.0}},
    {
        "kind": "rf",
        "params": {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 2, "max_features": "sqrt"},
    },
)


def _build_pipeline(kind: str, params: dict[str, Any], seed: int) -> Pipeline:
    if kind == "lr":
        clf = LogisticRegression(max_iter=2000, C=float(params.get("C", 1.0)), random_state=seed)
    elif kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=params.get("max_depth", 3),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            max_features=params.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown classifier kind: {kind}")

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )


def _extract_matrix(
    records: list[dict[str, Any]],
) -> tuple[list[int], np.ndarray, list[str]]:
    eligible_idx: list[int] = []
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for i, rec in enumerate(records):
        if rec.get("qc_status") in ("fail", "unavailable"):
            continue
        try:
            vec = extract_g11_values(rec["features"])
        except ValueError:
            continue
        eligible_idx.append(i)
        rows.append(vec)
        if "label" in rec and rec["label"] is not None:
            labels.append(canonical_label(rec["label"]))
    if not rows:
        return [], np.empty((0, len(G11_FEATURES)), dtype=np.float64), []
    return eligible_idx, np.vstack(rows), labels


@dataclass
class DiseaseClassifier:
    """Trained G11 disease candidate classifier serialized with joblib."""

    estimator: Pipeline
    kind: str
    params: dict[str, Any]
    feature_names: tuple[str, ...] = G11_FEATURES
    classes: tuple[str, ...] = CLASSES
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_one(
        self,
        features: dict[str, Any],
        *,
        qc_status: str = "pass",
        case_id: str = "",
    ) -> dict[str, Any]:
        """Predicts normalized class scores and review-required candidate for one case."""
        base: dict[str, Any] = {
            "case_id": case_id,
            "decision_status": "insufficient_data",
            "predicted_label": None,  # Research candidates are never autonomous diagnoses.
            "top_candidate": None,
            "candidate_ranking": [],
            "class_scores": {},
            "top_margin": None,
            "entropy": None,
            "review_reasons": [],
            "model_kind": self.kind,
            "feature_profile": "G11",
            "limitations": list(LIMITATIONS),
        }
        if qc_status in ("fail", "unavailable"):
            base["review_reasons"] = ["CASE_QC_FAILED_OR_UNAVAILABLE"]
            return base

        try:
            vec = extract_g11_values(features).reshape(1, -1)
        except ValueError as exc:
            base["review_reasons"] = [f"MISSING_G11_FEATURE: {exc}"]
            return base

        proba = self.estimator.predict_proba(vec)[0]
        raw_scores = {str(lbl): float(val) for lbl, val in zip(self.estimator.classes_, proba)}
        scores = {cls: raw_scores.get(cls, 0.0) for cls in self.classes}
        ranked = sorted(self.classes, key=lambda c: (-scores[c], self.classes.index(c)))
        top = ranked[0]
        margin = float(scores[ranked[0]] - scores[ranked[1]])
        entropy = float(-sum(v * math.log(v) for v in scores.values() if v > 0))

        reasons = ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"]
        if qc_status == "warn" or any(
            isinstance(features.get(n), dict) and features[n].get("status") == "warn"
            for n in self.feature_names
        ):
            reasons.append("QC_WARNING_REQUIRES_REVIEW")

        return {
            **base,
            "decision_status": "review_required",
            "predicted_label": None,
            "top_candidate": top,
            "candidate_ranking": ranked,
            "class_scores": scores,
            "top_margin": margin,
            "entropy": entropy,
            "review_reasons": reasons,
        }


def _bootstrap_macro_f1_ci(
    y_true: list[str],
    y_pred: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[float] | None:
    """Computes bootstrap 95% CI of macro-F1 over classes present in each resample."""
    n = len(y_true)
    if n < 2:
        return None
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_pred)
    rng = np.random.default_rng(int(seed))
    scores: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        y_sub = y_arr[idx]
        p_sub = p_arr[idx]
        present = [c for c in CLASSES if c in y_sub]
        if not present:
            continue
        scores.append(
            float(f1_score(y_sub, p_sub, labels=present, average="macro", zero_division=0))
        )
    if not scores:
        return None
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate_predictions(rows: list[dict[str, Any]], *, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Evaluates disease candidate predictions against ground-truth dataset labels."""
    if not rows:
        raise ValueError("Need at least one prediction row to evaluate")
    attempted = len(rows)
    scored = [r for r in rows if r.get("class_scores")]
    y_all = [canonical_label(r["label"]) for r in rows]
    pred_all = [r.get("top_candidate") or "__missing__" for r in rows]
    all_macro_f1 = float(
        f1_score(y_all, pred_all, labels=list(CLASSES), average="macro", zero_division=0)
    )

    if not scored:
        return {
            "all_attempted": attempted,
            "scored_patients": 0,
            "score_coverage": 0.0,
            "accuracy": None,
            "macro_f1": None,
            "macro_f1_ci95": None,
            "per_class_f1": {cls: None for cls in CLASSES},
            "balanced_accuracy": None,
            "all_attempted_macro_f1": all_macro_f1,
            "confusion_matrix": np.zeros((len(CLASSES), len(CLASSES)), dtype=int).tolist(),
            "class_order": list(CLASSES),
        }

    y_scored = [canonical_label(r["label"]) for r in scored]
    p_scored = [max(CLASSES, key=lambda c: r["class_scores"][c]) for r in scored]
    cm = confusion_matrix(y_scored, p_scored, labels=list(CLASSES))
    present = [c for c in CLASSES if c in y_scored]
    bal_acc = float(
        np.mean([sum(a == c and b == c for a, b in zip(y_scored, p_scored)) / y_scored.count(c) for c in present])
    )
    raw_per_class = f1_score(y_scored, p_scored, labels=list(CLASSES), average=None, zero_division=0)
    per_class_f1: dict[str, float | None] = {}
    for cls, score in zip(CLASSES, raw_per_class):
        if cls in y_scored or cls in p_scored:
            per_class_f1[cls] = float(score)
        else:
            per_class_f1[cls] = None

    return {
        "all_attempted": attempted,
        "scored_patients": len(scored),
        "score_coverage": float(len(scored) / attempted),
        "accuracy": float(accuracy_score(y_scored, p_scored)),
        "macro_f1": float(
            f1_score(y_scored, p_scored, labels=list(CLASSES), average="macro", zero_division=0)
        ),
        "macro_f1_ci95": _bootstrap_macro_f1_ci(y_scored, p_scored, n_boot=n_boot, seed=seed),
        "per_class_f1": per_class_f1,
        "balanced_accuracy": bal_acc,
        "all_attempted_macro_f1": all_macro_f1,
        "confusion_matrix": cm.tolist(),
        "class_order": list(CLASSES),
    }


def nested_cv_fit(
    records: list[dict[str, Any]],
    *,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
    candidates: tuple[dict[str, Any], ...] = DEFAULT_CANDIDATES,
) -> tuple[DiseaseClassifier, dict[str, Any]]:
    """Runs patient-level stratified 5x3 nested CV (LR vs RF on G11) and fits the final model."""
    ordered = sorted(records, key=lambda r: str(r["case_id"]))
    ids = [str(r["case_id"]) for r in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case_id in training records")
    y_all = [canonical_label(r["label"]) for r in ordered]

    if set(y_all) != set(CLASSES) or min(y_all.count(c) for c in CLASSES) < outer_folds:
        raise ValueError(f"Each of the 5 classes requires at least {outer_folds} patients")

    outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    outer_splits = list(outer_cv.split(np.zeros(len(y_all)), y_all))

    oof_rows: list[dict[str, Any]] = []
    fold_reports: list[dict[str, Any]] = []
    candidate_scores: dict[int, list[float]] = {idx: [] for idx in range(len(candidates))}

    for fold, (train_idx, test_idx) in enumerate(outer_splits):
        train_recs = [ordered[i] for i in train_idx]
        test_recs = [ordered[i] for i in test_idx]
        y_train = [y_all[i] for i in train_idx]

        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + fold + 1)
        inner_splits = list(inner_cv.split(np.zeros(len(y_train)), y_train))

        best_cand_idx = -1
        best_inner_score = -1.0
        trials: list[dict[str, Any]] = []

        for c_idx, cand in enumerate(candidates):
            inner_preds: list[str] = []
            inner_labels: list[str] = []
            for j, (a_idx, b_idx) in enumerate(inner_splits):
                fit_recs = [train_recs[i] for i in a_idx]
                held_recs = [train_recs[i] for i in b_idx]
                elig, X_fit, y_fit = _extract_matrix(fit_recs)
                if len(set(y_fit)) < len(CLASSES):
                    for r in held_recs:
                        inner_labels.append(canonical_label(r["label"]))
                        inner_preds.append("__missing__")
                    continue
                pipe = _build_pipeline(cand["kind"], cand["params"], seed=seed + j)
                pipe.fit(X_fit, y_fit)
                clf = DiseaseClassifier(estimator=pipe, kind=cand["kind"], params=cand["params"])
                for r in held_recs:
                    pred = clf.predict_one(
                        r["features"], qc_status=r.get("qc_status", "pass"), case_id=r["case_id"]
                    )
                    inner_labels.append(canonical_label(r["label"]))
                    inner_preds.append(pred["top_candidate"] or "__missing__")

            score = float(
                f1_score(inner_labels, inner_preds, labels=list(CLASSES), average="macro", zero_division=0)
            )
            candidate_scores[c_idx].append(score)
            trials.append({"kind": cand["kind"], "params": cand["params"], "inner_macro_f1": score})
            if score > best_inner_score:
                best_inner_score = score
                best_cand_idx = c_idx

        chosen = candidates[best_cand_idx]
        _, X_tr, y_tr = _extract_matrix(train_recs)
        outer_pipe = _build_pipeline(chosen["kind"], chosen["params"], seed=seed + fold)
        outer_pipe.fit(X_tr, y_tr)
        outer_clf = DiseaseClassifier(estimator=outer_pipe, kind=chosen["kind"], params=chosen["params"])

        for r in test_recs:
            pred = outer_clf.predict_one(
                r["features"], qc_status=r.get("qc_status", "pass"), case_id=r["case_id"]
            )
            oof_rows.append({**pred, "label": canonical_label(r["label"]), "outer_fold": fold})

        fold_reports.append(
            {
                "outer_fold": fold,
                "selected_kind": chosen["kind"],
                "selected_params": chosen["params"],
                "trials": trials,
            }
        )

    mean_inner = {c_idx: float(np.mean(scores)) for c_idx, scores in candidate_scores.items()}
    final_idx = max(mean_inner, key=mean_inner.__getitem__)
    final_cand = candidates[final_idx]

    elig_idx, X_all, y_elig = _extract_matrix(ordered)
    if len(set(y_elig)) < len(CLASSES):
        raise ValueError("Eligible training cohort does not cover all 5 classes")

    final_pipe = _build_pipeline(final_cand["kind"], final_cand["params"], seed=seed)
    final_pipe.fit(X_all, y_elig)

    oof_eval = evaluate_predictions(oof_rows)
    classifier = DiseaseClassifier(
        estimator=final_pipe,
        kind=final_cand["kind"],
        params=final_cand["params"],
        metadata={
            "seed": seed,
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "training_patient_ids": [ordered[i]["case_id"] for i in elig_idx],
            "training_attempted": len(ordered),
            "training_eligible": len(elig_idx),
            "oof_accuracy": oof_eval["accuracy"],
            "oof_macro_f1": oof_eval["macro_f1"],
            "mean_inner_macro_f1": {
                candidates[i]["kind"]: score for i, score in mean_inner.items()
            },
        },
    )
    report = {
        "selected_kind": final_cand["kind"],
        "selected_params": final_cand["params"],
        "mean_inner_macro_f1": classifier.metadata["mean_inner_macro_f1"],
        "oof_evaluation": oof_eval,
        "folds": fold_reports,
        "oof_predictions": oof_rows,
    }
    return classifier, report


def save_classifier(classifier: DiseaseClassifier, path: Path | str) -> Path:
    """Persists a DiseaseClassifier artifact atomically via a temp file and Path.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{dest.name}.tmp-", suffix=".joblib", dir=dest.parent, delete=False
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        joblib.dump(classifier, tmp_path)
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_classifier(path: Path | str) -> DiseaseClassifier:
    """Loads a DiseaseClassifier artifact saved with joblib."""
    obj = joblib.load(Path(path))
    if not isinstance(obj, DiseaseClassifier):
        raise TypeError(f"Expected DiseaseClassifier in {path}, got {type(obj).__name__}")
    return obj
