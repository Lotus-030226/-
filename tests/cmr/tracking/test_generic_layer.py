"""Tests the generic cmr.tracking layer for domain-agnostic reuse."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import optuna
import pytest

from cmr.tracking import (
    aggregate_seed_metrics,
    compare_score_tables,
    export_report,
    format_comparison_markdown,
    run_optuna_study,
    run_seed_group,
    sqlite_uri_for_path,
)

TRACKING_PKG_DIR = Path(__file__).resolve().parents[3] / "src" / "cmr" / "tracking"
FORBIDDEN_IMPORT_PREFIXES = (
    "cmr.seg",
    "cmr.aha",
    "cmr.clinical",
    "cmr.disease",
    "cmr.data",
    "cmr.pipeline",
    "cmr.viz",
    "cmr",
)
FORBIDDEN_TERMS = (
    "cmr",
    "acdc",
    "cardiac",
    "ventricle",
    "myocard",
    "aha17",
    "bullseye",
    "lvef",
    "edv",
    "esv",
    "unet",
)


def test_generic_layer_has_no_cardiac_imports_or_terms() -> None:
    """Verifies src/cmr/tracking/ has zero domain imports or cardiac terms."""
    py_files = sorted(TRACKING_PKG_DIR.glob("*.py"))
    assert py_files, f"No Python files found in {TRACKING_PKG_DIR}"

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        lowered = source.lower()
        for term in FORBIDDEN_TERMS:
            assert term not in lowered, f"Forbidden cardiac term {term!r} found in {path.name}"

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in FORBIDDEN_IMPORT_PREFIXES:
                        assert not (
                            alias.name == prefix or alias.name.startswith(f"{prefix}.")
                        ), f"Forbidden import {alias.name!r} in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    for prefix in FORBIDDEN_IMPORT_PREFIXES:
                        assert not (
                            node.module == prefix or node.module.startswith(f"{prefix}.")
                        ), f"Forbidden from-import {node.module!r} in {path.name}"


def test_generic_tune_compare_export_with_fake_regression_rmse(tmp_path: Path) -> None:
    """Runs tune, compare, and export using a fake regression metric (val/rmse, minimize)."""
    search_space = {
        "alpha": {"target": "model.alpha", "type": "float", "low": 0.01, "high": 2.0, "log": True},
        "degree": {"target": "model.degree", "type": "categorical", "choices": [1, 2]},
    }
    storage_db = tmp_path / "optuna.db"
    best_yaml = tmp_path / "tuned" / "reg_study.yaml"

    def fake_regression_objective(trial_num, params, reporter, tracker):
        alpha = float(params["alpha"])
        degree = int(params["degree"])
        # Uses a synthetic parabola with a minimum near alpha=0.5, degree=2.
        base_rmse = abs(alpha - 0.5) + (0.0 if degree == 2 else 0.3)
        for step in (1, 2):
            val_rmse = base_rmse + 0.1 / step
            tracker.log_metrics({"val/rmse": val_rmse}, step=step)
            reporter.report(val_rmse, step=step)
        return {"val/rmse": base_rmse + 0.05}

    study_res = run_optuna_study(
        study_name="fake_regression",
        search_space=search_space,
        objective_fn=fake_regression_objective,
        objective_metric="val/rmse",
        direction="minimize",
        n_trials=4,
        storage_path=storage_db,
        pruner_config={"type": "median", "n_startup_trials": 2, "n_warmup_steps": 1},
        sampler_seed=7,
        experiment_name="regression-tune",
        local_root=tmp_path,
        base_config={"model": {"alpha": 1.0, "degree": 1}},
        best_config_out=best_yaml,
    )

    assert study_res["direction"] == "minimize"
    assert study_res["objective_metric"] == "val/rmse"
    assert study_res["n_trials_total"] == 4
    assert study_res["n_complete"] >= 2
    assert study_res["prune_checks"] >= 4
    assert study_res["best_value"] is not None
    assert best_yaml.is_file()

    # Compares two synthetic per-sample regression error tables (lower RMSE is better).
    rows_a = [{"sample_id": f"s{i}", "rmse": 1.2 + 0.05 * i} for i in range(12)]
    rows_b = [{"sample_id": f"s{i}", "rmse": 0.9 + 0.05 * i} for i in range(12)]
    paired = compare_score_tables(
        rows_a,
        rows_b,
        id_cols=("sample_id",),
        metric_cols=("rmse",),
        label_a="baseline",
        label_b="tuned",
        n_boot=300,
        seed=42,
    )
    assert len(paired) == 1
    assert paired[0]["n_paired"] == 12
    assert paired[0]["mean_diff"] == pytest.approx(-0.3, abs=1e-6)
    assert paired[0]["p_value"] is not None and paired[0]["p_value"] < 0.01
    assert paired[0]["ci95_high"] < 0.0

    md = format_comparison_markdown(
        {
            "ref_a": {"label": "baseline"},
            "ref_b": {"label": "tuned"},
            "split_warnings": [],
            "paired_tests": paired,
            "scalar_comparison": [],
        }
    )
    assert "baseline" in md and "tuned" in md

    # Exports generic tables and plots including Optuna history and importance.
    study_obj = optuna.load_study(
        study_name="fake_regression",
        storage=sqlite_uri_for_path(storage_db),
    )
    export_dir = tmp_path / "export"
    written = export_report(
        [
            {"run": "baseline", "val_rmse": float(np.mean([r["rmse"] for r in rows_a]))},
            {"run": "tuned", "val_rmse": float(np.mean([r["rmse"] for r in rows_b]))},
        ],
        export_dir,
        run_histories={
            "baseline": {"epoch": [1, 2, 3], "val_rmse": [1.5, 1.3, 1.2]},
            "tuned": {"epoch": [1, 2, 3], "val_rmse": [1.3, 1.0, 0.9]},
        },
        curves_metrics=("val_rmse",),
        score_distributions={
            "baseline": [r["rmse"] for r in rows_a],
            "tuned": [r["rmse"] for r in rows_b],
        },
        score_ylabel="RMSE",
        optuna_study=study_obj,
        report_title="Fake Regression Report",
    )
    for key in (
        "summary_csv",
        "summary_md",
        "training_curves",
        "score_boxplot",
        "optuna_history",
        "optuna_importance",
    ):
        assert key in written and written[key].is_file()


def test_pruning_path_triggers_trial_pruned(tmp_path: Path) -> None:
    """Verifies MedianPruner prunes a clearly worse trial via TrialReporter."""
    storage_db = tmp_path / "prune.db"
    search_space = {"x": {"type": "categorical", "choices": [0, 1]}}

    def objective(trial_num, params, reporter, tracker):
        # Gives trial 0 a low RMSE. Later trials report a much worse intermediate RMSE.
        score = 0.1 if trial_num == 0 else 10.0
        for step in (1, 2, 3):
            reporter.report(score, step=step)
        return {"val/rmse": score}

    res = run_optuna_study(
        study_name="prune_check",
        search_space=search_space,
        objective_fn=objective,
        objective_metric="val/rmse",
        direction="minimize",
        n_trials=3,
        storage_path=storage_db,
        pruner_config={"type": "median", "n_startup_trials": 1, "n_warmup_steps": 0},
        sampler_seed=0,
        local_root=tmp_path,
    )
    assert res["n_complete"] == 1
    assert res["n_pruned"] == 2
    assert res["prune_checks"] >= 3


def test_seed_group_aggregation_preserves_missing_values(tmp_path: Path) -> None:
    """Verifies aggregate_seed_metrics and run_seed_group compute mean ± SD without zero-filling."""
    agg = aggregate_seed_metrics(
        [
            {"score": 0.80, "missing_metric": None},
            {"score": 0.90, "missing_metric": float("nan")},
        ]
    )
    assert agg["score"]["mean"] == pytest.approx(0.85)
    assert agg["score"]["sd"] == pytest.approx(np.std([0.80, 0.90], ddof=1))
    assert agg["missing_metric"]["n"] == 0
    assert agg["missing_metric"]["mean"] is None

    group_out = run_seed_group(
        [42, 43],
        lambda seed, grp, parent_id: {"metrics": {"val/rmse": 0.5 + 0.1 * (seed - 42)}},
        group_name="reg-seeds",
        experiment_name="seed-test",
        local_root=tmp_path,
    )
    assert group_out["summary"]["val/rmse"]["mean"] == pytest.approx(0.55)
    assert group_out["summary"]["val/rmse"]["sd"] is not None
