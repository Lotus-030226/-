"""Tests metrics, compare, export, analyze-groups, and the CLI."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from cmr.aha.groups import benjamini_hochberg_fdr, summarize_group_aha_rows
from cmr.aha.metrics import SEGMENT_17_REASON, SEGMENT_LEVEL, SEGMENT_NAMES
from cmr.cli import build_parser
from cmr.clinical.metrics import CLASSES, paired_metric_errors
from cmr.disease.classifier import evaluate_predictions
from cmr.report import export_cmr_report
from cmr.seg.metrics import (
    finalize_global_counts,
    init_global_counts,
    update_global_counts,
    volume_segmentation_metrics,
)
from cmr.tracking import compare_runs_or_groups, format_comparison_markdown
from cmr.viz.figures import plot_group_bullseye_panel


def test_volume_segmentation_metrics_precision_recall_and_empty_semantics() -> None:
    """Verifies that the code computes precision/recall and undefined ratios stay None."""
    gt = np.zeros((16, 16, 4), dtype=np.uint8)
    pred = np.zeros((16, 16, 4), dtype=np.uint8)
    gt[4:10, 4:10, 1:3] = 3  # LV
    pred[5:11, 4:10, 1:3] = 3  # shifted LV
    gt[2:4, 2:4, 1] = 1  # RV present in GT, empty in pred

    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    res = volume_segmentation_metrics(gt, pred, affine)

    assert res["LV"]["precision"] == pytest.approx(5 / 6)
    assert res["LV"]["recall"] == pytest.approx(5 / 6)
    assert res["RV"]["precision"] is None  # 0/0 stays None, never zero
    assert res["RV"]["recall"] == 0.0
    assert res["MYO"]["precision"] is None
    assert res["MYO"]["recall"] is None

    counts = init_global_counts()
    update_global_counts(counts, gt, pred)
    gm = finalize_global_counts(counts)
    assert gm["structures"]["LV"]["precision"] == pytest.approx(5 / 6)
    assert gm["structures"]["LV"]["recall"] == pytest.approx(5 / 6)


def test_clinical_pearson_r_and_disease_bootstrap_ci() -> None:
    """Verifies Pearson r in clinical errors and bootstrap 95% CI + per-class F1 in disease eval."""
    gt = {f"p{i}": {"lv_ef_pct": 40.0 + 5.0 * i} for i in range(6)}
    pred = {f"p{i}": {"lv_ef_pct": 41.0 + 5.0 * i} for i in range(6)}
    pe = paired_metric_errors(gt, pred, ("lv_ef_pct",))
    assert pe["lv_ef_pct"]["pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert pe["lv_ef_pct"]["bias"] == pytest.approx(1.0)

    # Evaluates disease with bootstrap 95% CI and per-class F1.
    rows = []
    for idx, cls in enumerate(CLASSES):
        for rep in range(2):
            scores = {c: (0.8 if c == cls else 0.05) for c in CLASSES}
            rows.append(
                {
                    "case_id": f"{cls}_{rep}",
                    "label": cls,
                    "top_candidate": cls,
                    "class_scores": scores,
                }
            )
    ev = evaluate_predictions(rows, n_boot=200, seed=42)
    assert ev["accuracy"] == pytest.approx(1.0)
    assert ev["macro_f1"] == pytest.approx(1.0)
    assert ev["macro_f1_ci95"] == [1.0, 1.0]
    assert all(ev["per_class_f1"][c] == pytest.approx(1.0) for c in CLASSES)

    # Checks a small sample (1 per class). Resamples omit classes, yet perfect predictions stay [1.0, 1.0].
    tiny_rows = [
        {
            "case_id": f"one_{cls}",
            "label": cls,
            "top_candidate": cls,
            "class_scores": {c: (0.9 if c == cls else 0.025) for c in CLASSES},
        }
        for cls in CLASSES
    ]
    ev_tiny = evaluate_predictions(tiny_rows, n_boot=200, seed=42)
    assert ev_tiny["macro_f1"] == pytest.approx(1.0)
    assert ev_tiny["macro_f1_ci95"] == [1.0, 1.0]


def test_benjamini_hochberg_fdr_and_group_analysis(tmp_path: Path) -> None:
    """Verifies BH-FDR monotonicity, Mann-Whitney U group summary, and segment 17 N/A."""
    qvals = benjamini_hochberg_fdr([0.001, 0.04, None, 0.2])
    assert qvals[2] is None
    assert qvals[0] <= qvals[1] <= qvals[3]
    assert qvals[0] == pytest.approx(0.003)

    def _fake_rows(base_ed: float, base_es: float) -> list[dict]:
        rows = []
        for seg_id in range(1, 18):
            if seg_id == 17:
                rows.append(
                    {
                        "segment_id": 17,
                        "segment_name": SEGMENT_NAMES[17],
                        "level": SEGMENT_LEVEL[17],
                        "status": "unavailable",
                        "reason": SEGMENT_17_REASON,
                        "thickness_ED_median_mm": None,
                        "thickness_ES_median_mm": None,
                        "thickness_ED_mean_mm": None,
                        "thickness_ES_mean_mm": None,
                        "wall_thickening_pct": None,
                    }
                )
            else:
                wt = (base_es - base_ed) / base_ed * 100.0
                rows.append(
                    {
                        "segment_id": seg_id,
                        "segment_name": SEGMENT_NAMES[seg_id],
                        "level": SEGMENT_LEVEL[seg_id],
                        "status": "pass",
                        "reason": None,
                        "thickness_ED_median_mm": base_ed,
                        "thickness_ES_median_mm": base_es,
                        "thickness_ED_mean_mm": base_ed,
                        "thickness_ES_mean_mm": base_es,
                        "wall_thickening_pct": wt,
                    }
                )
        return rows

    records = []
    for i in range(5):
        records.append({"case_id": f"nor_{i}", "group": "NOR", "aha_rows": _fake_rows(7.0 + 0.1 * i, 11.0)})
        records.append({"case_id": f"hcm_{i}", "group": "HCM", "aha_rows": _fake_rows(15.0 + 0.1 * i, 19.0)})

    analysis = summarize_group_aha_rows(records)
    seg17_rows = [r for r in analysis["group_summary_rows"] if r["segment_id"] == 17]
    assert all(r["status"] == "unavailable" and r["ed_median"] is None for r in seg17_rows)
    hcm_ed_tests = [
        r for r in analysis["test_rows"] if r["group"] == "HCM" and r["metric_short"] == "ed"
    ]
    assert len(hcm_ed_tests) == 16
    assert all(r["significant_fdr05"] for r in hcm_ed_tests)

    panel = plot_group_bullseye_panel(
        analysis["panel_medians"]["ed"],
        tmp_path / "panel_ed.png",
        significant_segments=analysis["significant_by_metric"]["ed"],
        group_counts=analysis["group_counts"],
    )
    assert panel.is_file()


def _write_synthetic_eval_dir(folder: Path, dice_offset: float, split: str = "testing") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "segmentation_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "phase", "structure", "dice"])
        w.writeheader()
        for i in range(6):
            for phase in ("ED", "ES"):
                for struct, base in (("RV", 0.85), ("MYO", 0.82), ("LV", 0.90)):
                    w.writerow(
                        {
                            "case_id": f"patient{i:03d}",
                            "phase": phase,
                            "structure": struct,
                            "dice": base + dice_offset + 0.005 * i,
                        }
                    )

    with (folder / "clinical_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        cols = [
            "case_id",
            "gt_lv_edv_ml",
            "unet_lv_edv_ml",
            "gt_rv_edv_ml",
            "unet_rv_edv_ml",
            "gt_lv_ef_pct",
            "unet_lv_ef_pct",
            "gt_rv_ef_pct",
            "unet_rv_ef_pct",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in range(6):
            w.writerow(
                {
                    "case_id": f"patient{i:03d}",
                    "gt_lv_edv_ml": 120 + 5 * i,
                    "unet_lv_edv_ml": 121 + 5 * i,
                    "gt_rv_edv_ml": 110 + 4 * i,
                    "unet_rv_edv_ml": 111 + 4 * i,
                    "gt_lv_ef_pct": 55 + i,
                    "unet_lv_ef_pct": 54 + i,
                    "gt_rv_ef_pct": 52 + i,
                    "unet_rv_ef_pct": 51 + i,
                }
            )

    with (folder / "disease_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "dataset_label_FOR_EVALUATION"])
        w.writeheader()
        for i in range(6):
            w.writerow({"case_id": f"patient{i:03d}", "dataset_label_FOR_EVALUATION": CLASSES[i % len(CLASSES)]})

    with (folder / "history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "train_dice", "val_dice", "val_miou", "lr"])
        w.writeheader()
        for ep in (1, 2, 3):
            w.writerow(
                {
                    "epoch": ep,
                    "train_loss": 1.0 - 0.2 * ep,
                    "val_loss": 1.1 - 0.2 * ep,
                    "train_dice": 0.5 + 0.1 * ep,
                    "val_dice": 0.45 + 0.1 * ep + dice_offset,
                    "val_miou": 0.4 + 0.1 * ep,
                    "lr": 1e-3,
                }
            )

    summary = {
        "split": split,
        "n_patients": 6,
        "segmentation": {
            "per_volume_mean_dice": 0.86 + dice_offset,
            "per_volume_dice": {"RV": 0.85 + dice_offset, "MYO": 0.82 + dice_offset, "LV": 0.90 + dice_offset},
            "global_dice": {"mean": 0.86 + dice_offset, "RV": 0.85, "MYO": 0.82, "LV": 0.90},
        },
        "aha": {"ed_regional_thickness_mae_mm": 0.8},
        "disease": {
            "gt": {"accuracy": 0.9, "macro_f1": 0.9, "confusion_matrix": np.eye(5, dtype=int).tolist()},
            "unet": {"accuracy": 0.85, "macro_f1": 0.85, "confusion_matrix": np.eye(5, dtype=int).tolist()},
        },
        "inference_time_per_patient_seconds": {"mean": 0.25},
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return folder


def test_compare_and_export_on_synthetic_eval_dirs(tmp_path: Path) -> None:
    """Verifies paired Wilcoxon comparison, split policy warning/strict, and full report export."""
    dir_a = _write_synthetic_eval_dir(tmp_path / "eval_a", dice_offset=0.0, split="testing")
    dir_b = _write_synthetic_eval_dir(tmp_path / "eval_b", dice_offset=0.03, split="testing")

    comp = compare_runs_or_groups(
        str(dir_a),
        str(dir_b),
        score_artifact="segmentation_metrics.csv",
        id_cols=("case_id", "phase", "structure"),
        metric_cols=("dice",),
        group_col="structure",
        tag_prefix="cmr",
        split_policy="warn",
        n_boot=200,
    )
    assert comp["split_warnings"], "Comparing test split must emit a warning"
    overall = next(r for r in comp["paired_tests"] if r["stratum"] == "overall")
    assert overall["mean_diff"] == pytest.approx(0.03, abs=1e-6)
    assert overall["p_value"] < 0.01
    assert "Paired Wilcoxon" in format_comparison_markdown(comp)

    with pytest.raises(ValueError):
        compare_runs_or_groups(
            str(dir_a),
            str(dir_b),
            score_artifact="segmentation_metrics.csv",
            id_cols=("case_id", "phase", "structure"),
            metric_cols=("dice",),
            split_policy="strict",
        )

    out_dir = tmp_path / "docs_results"
    written = export_cmr_report([str(dir_a), str(dir_b)], out_dir)
    for expected in (
        "summary_csv",
        "summary_md",
        "training_curves",
        "score_boxplot",
        "class_feature_distribution",
    ):
        assert expected in written and Path(written[expected]).is_file()
    assert any(k.startswith("clinical_agreement") for k in written)
    assert any(k.startswith("confusion_matrices") for k in written)


def test_cli_parser_supports_all_new_commands() -> None:
    """Verifies build_parser parses train --seeds/--register, tune, tracking, compare, export, analyze-groups."""
    parser = build_parser()

    a1 = parser.parse_args(["train", "--seeds", "42", "43", "44", "--group", "g1"])
    assert a1.seeds == [42, 43, 44] and a1.group == "g1"

    a2 = parser.parse_args(["train", "--register", "--alias", "champion"])
    assert a2.register is True and a2.alias == "champion"

    a3 = parser.parse_args(["tune", "--study", "s1", "--trials", "3", "--epochs", "2", "--limit", "16"])
    assert a3.study == "s1" and a3.trials == 3 and a3.epochs == 2 and a3.limit == 16

    a4 = parser.parse_args(["evaluate", "--checkpoint", "models:/cmr-unet2d@champion"])
    assert a4.checkpoint == "models:/cmr-unet2d@champion"

    a5 = parser.parse_args(["tracking", "sync", "--from", "outputs/_incoming/pc/mlflow", "--dry-run"])
    assert a5.tracking_cmd == "sync" and a5.from_store == Path("outputs/_incoming/pc/mlflow") and a5.dry_run is True

    a5b = parser.parse_args(["tracking", "verify-hashes", "checkpoints.sha256", "--root", "outputs/runs/r1"])
    assert a5b.tracking_cmd == "verify-hashes" and a5b.root == Path("outputs/runs/r1")

    a5c = parser.parse_args(["tracking", "merge-optuna", "--from", "outputs/_incoming/pc/optuna/optuna.db"])
    assert a5c.tracking_cmd == "merge-optuna" and a5c.from_db == Path("outputs/_incoming/pc/optuna/optuna.db")

    a6 = parser.parse_args(["compare", "run_a", "run_b"])
    assert a6.ref_a == "run_a" and a6.ref_b == "run_b"

    a7 = parser.parse_args(["export", "--runs", "r1", "r2", "--out", "docs/results/demo"])
    assert a7.runs == ["r1", "r2"]

    a8 = parser.parse_args(["analyze-groups"])
    assert a8.split == "training"


def test_export_local_seed_runs_writes_seed_groups_csv(tmp_path: Path) -> None:
    """Checks that an export of local run folders with group_name in metrics.json produces seed_groups.csv."""
    run_dirs: list[str] = []
    for seed, val_dice in ((42, 0.85), (43, 0.89)):
        rdir = tmp_path / f"ablation-seed{seed}"
        rdir.mkdir(parents=True)
        (rdir / "metrics.json").write_text(
            json.dumps(
                {
                    "group_name": "seed-ablation",
                    "device": "cpu",
                    "best_epoch": 2,
                    "best_val_dice": val_dice,
                    "timing": {"total_seconds": 10.0, "first_epoch_seconds": 6.0, "mean_epoch_seconds": 5.0},
                    "runtime": {"batch_size": 32, "num_workers": 0, "pin_memory": False, "amp_dtype": "None", "compile": False},
                    "peak_memory_mb": 128.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        run_dirs.append(str(rdir))

    out_dir = tmp_path / "exported"
    written = export_cmr_report(run_dirs, out_dir)
    assert "seed_groups_csv" in written
    seed_csv = Path(written["seed_groups_csv"])
    assert seed_csv.is_file()
    content = seed_csv.read_text(encoding="utf-8")
    assert "seed-ablation" in content
    assert "±" in content
