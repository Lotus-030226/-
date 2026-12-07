"""Single CLI entry point.

Subcommands:
cmr preprocess | train | tune | evaluate | fit-classifier | predict | diagnose
| web | tracking | compare | export | analyze-groups | rag
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import time
from typing import Sequence

from cmr.aha.groups import analyze_aha_groups
from cmr.config import load_config
from cmr.data.acdc import find_patient_dir
from cmr.data.extra_sources import preprocess_extra_source
from cmr.data.preprocess import (
    CLIP_PERCENTILES,
    TARGET_SIZE,
    TARGET_SPACING_XY,
    preprocess_acdc,
)
from cmr.paths import get_paths, tracking_root, validate_safe_name
from cmr.data.volume_loader import default_case_id
from cmr.pipeline import evaluate_cohort, fit_classifier_pipeline, is_acdc_case, predict_case
from cmr.report import export_cmr_report
from cmr.seg.train import train_unet, train_unet_seeds
from cmr.seg.tune import tune_unet
from cmr.tracking import (
    check_run_dir_conflict,
    compare_runs_or_groups,
    format_comparison_markdown,
    import_runs_from_store,
    launch_offline_ui,
    merge_optuna_db,
    read_configured_uri,
    sync_offline_runs,
    tracking_status,
    verify_checkpoint_manifest,
)
from cmr.utils.device import get_device_config


def _is_model_uri(value: str | None) -> bool:
    return bool(value and value.startswith(("models:/", "runs:/")))


def build_parser() -> argparse.ArgumentParser:
    """Builds the top-level cmr argument parser."""
    parser = argparse.ArgumentParser(
        prog="cmr",
        description="Cardiac MRI research pipeline (segmentation, clinical metrics, AHA17, disease candidates, tracking, tuning).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    # cmr preprocess
    p_pre = sub.add_parser("preprocess", help="Run ACDC v2 2D preprocessing (1.25 mm, clip, Z-score, 256x256)")
    p_pre.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory")
    p_pre.add_argument("--out-dir", type=Path, default=None, help="Output directory for .pt slices")
    p_pre.add_argument("--val-fraction", type=float, default=None, help="Validation patient fraction")
    p_pre.add_argument("--seed", type=int, default=None, help="Random seed")
    p_pre.add_argument("--overwrite", action="store_true", help="Replace existing output directory")

    # cmr preprocess-extra
    p_pre_extra = sub.add_parser(
        "preprocess-extra",
        help="Preprocess an extra multi-source dataset into 2D training slices",
    )
    p_pre_extra.add_argument("--source", required=True, choices=("mnms",), help="Extra dataset source name")
    p_pre_extra.add_argument("--raw-dir", type=Path, required=True, help="Raw extra dataset directory")
    p_pre_extra.add_argument("--out-dir", type=Path, required=True, help="Output directory for preprocessed slices")
    p_pre_extra.add_argument("--overwrite", action="store_true", help="Replace existing output directory")
    p_pre_extra.add_argument("--limit-cases", type=int, default=None, help="Limit number of candidate cases")

    # cmr eval-extra
    p_ee = sub.add_parser("eval-extra", help="Evaluate a checkpoint on a preprocessed extra source, optionally one vendor")
    p_ee.add_argument("--checkpoint", type=Path, required=True, help="U-Net checkpoint path")
    p_ee.add_argument("--extra-dir", type=Path, required=True, help="Preprocessed extra source folder")
    p_ee.add_argument("--vendors", nargs="+", default=None, help="Only these vendors (for example Canon)")
    p_ee.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_ee.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_ee.add_argument("--exclude-cases-from", type=Path, default=None, help="extra_cases.json (or run directory) whose cases are removed from the evaluation")

    # cmr train
    p_train = sub.add_parser("train", help="Train 2D U-Net with TensorBoard and MLflow logging")
    p_train.add_argument("--name", default=None, help="Run folder name under outputs/runs/")
    p_train.add_argument("--data-dir", type=Path, default=None, help="Preprocessed v2 .pt directory")
    p_train.add_argument("--out-dir", type=Path, default=None, help="Runs root directory (default: outputs/runs)")
    p_train.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    p_train.add_argument("--batch-size", type=int, default=None, help="Training batch size")
    p_train.add_argument("--lr", type=float, default=None, help="Initial learning rate")
    p_train.add_argument("--seed", type=int, default=None, help="Random seed")
    p_train.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                         help="Override a config value by dotted path, e.g. train.loss=ce (repeatable; value parsed as YAML)")
    p_train.add_argument("--skip-test", action="store_true", help="Do not evaluate the test split after training (use for ablation steps)")
    p_train.add_argument("--ablation-step", default=None, help="Label of this ablation step (stored in config and MLflow tag)")
    p_train.add_argument("--seeds", type=int, nargs="+", default=None, help="Run repeated seeds under one group tag")
    p_train.add_argument("--group", default=None, help="Optional group tag name (used with --seeds or single run)")
    p_train.add_argument("--limit", type=int, default=None, help="Limit slices per split for quick checks")
    p_train.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_train.add_argument("--register", action="store_true", help="Register best.pt in MLflow Model Registry (cmr-unet2d)")
    p_train.add_argument("--alias", default="champion", choices=("champion", "candidate"), help="Model Registry alias when --register is set")
    p_train.add_argument("--experiment", default="cmr-unet2d", help="MLflow experiment name")
    p_train.add_argument("--no-track", action="store_true", help="Disable MLflow tracking for this run")

    # cmr tune
    p_tune = sub.add_parser("tune", help="Tune 2D U-Net hyperparameters with Optuna (validation split only)")
    p_tune.add_argument("--study", required=True, help="Optuna study name (resumes if already exists)")
    p_tune.add_argument("--trials", type=int, default=10, help="Number of Optuna trials to run")
    p_tune.add_argument("--epochs", type=int, default=None, help="Epochs per trial")
    p_tune.add_argument("--limit", type=int, default=None, help="Limit slices per split for quick checks")
    p_tune.add_argument("--tune-config", type=Path, default=None, help="Tuning YAML (default: configs/tune.yaml)")
    p_tune.add_argument("--data-dir", type=Path, default=None, help="Preprocessed v2 .pt directory")
    p_tune.add_argument("--out-dir", type=Path, default=None, help="Runs root directory for trial artifacts")
    p_tune.add_argument("--storage", type=Path, default=None, help="Optuna SQLite DB path (default: outputs/optuna/optuna.db)")
    p_tune.add_argument("--best-config-out", type=Path, default=None, help="Best config output YAML (default: configs/tuned/<study>.yaml)")
    p_tune.add_argument("--seed", type=int, default=None, help="Sampler and trial random seed")
    p_tune.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_tune.add_argument("--no-track", action="store_true", help="Disable MLflow logging")

    # cmr evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate U-Net, clinical metrics, AHA17, and classifier on a split")
    p_eval.add_argument("--checkpoint", type=str, default=None, help="U-Net checkpoint path or models:/cmr-unet2d@champion")
    p_eval.add_argument("--classifier", type=str, default=None, help="Joblib classifier path or models:/cmr-disease-rf@champion")
    p_eval.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory")
    p_eval.add_argument("--split", default=None, choices=("training", "testing"), help="ACDC split to evaluate")
    p_eval.add_argument("--name", default=None, help="Evaluation folder name under outputs/eval/")
    p_eval.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory")
    p_eval.add_argument("--patients", nargs="+", default=None, help="Optional subset of patient IDs")
    p_eval.add_argument("--figure-patients", nargs="+", default=None, help="Patient IDs to plot in figures/")
    p_eval.add_argument("--batch-size", type=int, default=None, help="Inference batch size")
    p_eval.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_eval.add_argument("--experiment", default="cmr-evaluate", help="MLflow experiment name")
    p_eval.add_argument("--no-track", action="store_true", help="Disable MLflow logging")

    # cmr fit-classifier
    p_fit = sub.add_parser("fit-classifier", help="Fit G11 disease classifier with 5x3 nested CV")
    p_fit.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory")
    p_fit.add_argument("--out", type=Path, default=None, help="Output joblib path")
    p_fit.add_argument("--seed", type=int, default=None, help="Random seed")
    p_fit.add_argument("--outer-folds", type=int, default=None, help="Outer CV folds")
    p_fit.add_argument("--inner-folds", type=int, default=None, help="Inner CV folds")
    p_fit.add_argument("--checkpoint", type=str, default=None, help="Optional U-Net checkpoint path or models:/ URI for test comparison")
    p_fit.add_argument("--no-eval-test", action="store_true", help="Skip test split evaluation")
    p_fit.add_argument("--overwrite", action="store_true", help="Replace existing classifier file")
    p_fit.add_argument("--device", default=None, help="Device override if evaluating a checkpoint")
    p_fit.add_argument("--register", action="store_true", help="Register classifier in MLflow Model Registry (cmr-disease-rf)")
    p_fit.add_argument("--alias", default="champion", choices=("champion", "candidate"), help="Model Registry alias when --register is set")
    p_fit.add_argument("--experiment", default="cmr-disease-classifier", help="MLflow experiment name")
    p_fit.add_argument("--no-track", action="store_true", help="Disable MLflow logging")

    # cmr predict
    p_pred = sub.add_parser("predict", help="Predict one patient case and write case.json and figures")
    p_pred.add_argument(
        "case",
        help="ACDC patient folder or ID (e.g. patient101), or a cine input: DICOM file, DICOM folder, zip of DICOM, 3D/4D NIfTI",
    )
    p_pred.add_argument("--checkpoint", type=str, default=None, help="U-Net checkpoint path or models:/cmr-unet2d@champion")
    p_pred.add_argument("--classifier", type=str, default=None, help="Joblib classifier path or models:/cmr-disease-rf@champion")
    p_pred.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory for ID lookup")
    p_pred.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: outputs/cases/<case>)")
    p_pred.add_argument("--batch-size", type=int, default=None, help="Inference batch size")
    p_pred.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_pred.add_argument("--series", default=None, help="DICOM series label (for example s-3f9a1c, shown in error messages) to use instead of the automatic choice")
    p_pred.add_argument("--ed", type=int, default=None, help="ED phase number, 1-based (DICOM/NIfTI input)")
    p_pred.add_argument("--es", type=int, default=None, help="ES phase number, 1-based (DICOM/NIfTI input)")
    p_pred.add_argument("--case-id", default=None, help="Case id for outputs (default: safe folder name or short hash)")
    p_pred.add_argument("--height-cm", type=float, default=None, help="Height for indexed metrics (DICOM/NIfTI input)")
    p_pred.add_argument("--weight-kg", type=float, default=None, help="Weight for indexed metrics (DICOM/NIfTI input)")
    p_pred.add_argument(
        "--orientation-guard",
        choices=("auto", "on", "off"),
        default="auto",
        help="In-plane orientation check (auto: on for DICOM, off for NIfTI)",
    )

    # cmr diagnose
    p_dx = sub.add_parser(
        "diagnose",
        help="Cine MRI input to a draft report (metrics, AHA17, candidates, RAG draft, HTML)",
        epilog="Exit codes: 0 report written (complete or no AI draft), 2 bad arguments or unsafe input, "
        "3 report written but not reliable (no disease statement), 4 report written but needs review or the AI step failed.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_dx.add_argument("input", help="DICOM folder, zip of DICOM, DICOM file, NIfTI file, or an ACDC patient folder")
    p_dx.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    p_dx.add_argument("--height-cm", type=float, default=None)
    p_dx.add_argument("--weight-kg", type=float, default=None)
    p_dx.add_argument("--arm", default=None, help="Arm of configs/rag_arms.yaml with rag: true, or none (default: diagnose.yaml)")
    p_dx.add_argument("--no-postproc", action="store_true", help="Skip the largest-3D-component clean-up")
    p_dx.add_argument("--series", default=None, help="DICOM series label to use instead of the automatic choice")
    p_dx.add_argument("--ed", type=int, default=None, help="ED phase number, 1-based")
    p_dx.add_argument("--es", type=int, default=None, help="ES phase number, 1-based")
    p_dx.add_argument("--checkpoint", type=str, default=None, help="U-Net checkpoint path")
    p_dx.add_argument("--classifier", type=str, default=None, help="Joblib classifier path")
    p_dx.add_argument("--index-dir", type=Path, default=None, help="RAG index folder (default: from diagnose.yaml)")
    p_dx.add_argument("--diagnose-config", type=Path, default=None, help="Path to diagnose.yaml")
    p_dx.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_dx.add_argument("--orientation-guard", choices=("auto", "on", "off"), default="auto")

    # cmr web
    p_web = sub.add_parser("web", help="Serve the web app (upload, progress, draft report, LLM settings)")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8786, help="Port (default 8786)")

    # cmr tracking status|sync|ui
    p_trk = sub.add_parser("tracking", help="Inspect, sync, or browse the MLflow tracking store")
    trk_sub = p_trk.add_subparsers(dest="tracking_cmd", required=True)

    p_trk_status = trk_sub.add_parser("status", help="Show tracking server reachability and offline run counts")
    p_trk_status.add_argument("--uri", default=None, help="Optional MLflow tracking URI override")

    p_trk_sync = trk_sub.add_parser(
        "sync",
        help="Import runs from a staged store (--from) into the Mac main store, or push offline runs to a remote URI",
    )
    p_trk_sync.add_argument(
        "--from",
        dest="from_store",
        type=Path,
        default=None,
        help="Pulled MLflow folder or .db file to import into the local Mac store (e.g. outputs/_incoming/pc/mlflow)",
    )
    p_trk_sync.add_argument(
        "--source-label",
        default="pc",
        help="Value for cmr.synced_from tag when importing with --from (default: pc)",
    )
    p_trk_sync.add_argument("--remote-uri", default=None, help="Optional remote MLflow URI for push sync")
    p_trk_sync.add_argument("--dry-run", action="store_true", help="Report unsynced runs without copying")

    p_trk_ui = trk_sub.add_parser("ui", help="Launch MLflow UI on the local SQLite store")
    p_trk_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_trk_ui.add_argument("--port", type=int, default=5001, help="Bind port (default: 5001)")

    p_trk_verify = trk_sub.add_parser("verify-hashes", help="Verify SHA-256 checkpoint manifest against a directory")
    p_trk_verify.add_argument("manifest", type=Path, help="Path to sha256sum manifest file")
    p_trk_verify.add_argument("--root", type=Path, required=True, help="Root directory containing hashed files")
    p_trk_verify.add_argument("--require-non-empty", action="store_true", help="Fail if the manifest contains zero entries")

    p_trk_conflict = trk_sub.add_parser(
        "check-conflict",
        help="Check whether an existing destination run directory differs from staged files",
    )
    p_trk_conflict.add_argument("staging_dir", type=Path, help="Staged run directory")
    p_trk_conflict.add_argument("dest_dir", type=Path, help="Permanent destination run directory")

    p_trk_merge = trk_sub.add_parser(
        "merge-optuna",
        help="Merge studies and trials from a staged Optuna SQLite DB into the permanent Mac DB",
    )
    p_trk_merge.add_argument(
        "--from",
        dest="from_db",
        type=Path,
        required=True,
        help="Source Optuna SQLite DB file or directory containing optuna.db",
    )
    p_trk_merge.add_argument(
        "--to",
        dest="to_db",
        type=Path,
        default=None,
        help="Destination Optuna SQLite DB (default: <tracking_root>/outputs/optuna/optuna.db)",
    )
    p_trk_merge.add_argument("--dry-run", action="store_true", help="Report studies/trials to merge without modifying destination")

    # cmr compare
    p_cmp = sub.add_parser("compare", help="Compare two runs, eval directories, CSVs, or seed groups with paired Wilcoxon tests")
    p_cmp.add_argument("ref_a", help="Baseline run ID, run name, group tag, eval folder, or CSV path")
    p_cmp.add_argument("ref_b", help="Candidate run ID, run name, group tag, eval folder, or CSV path")
    p_cmp.add_argument("--artifact", default="segmentation_metrics.csv", help="Per-sample score CSV artifact name")
    p_cmp.add_argument("--id-cols", nargs="+", default=["case_id", "phase", "structure"], help="Columns forming the unique sample key")
    p_cmp.add_argument("--metrics", nargs="+", default=["dice"], help="Score columns to compare with paired Wilcoxon tests")
    p_cmp.add_argument("--group-col", default="structure", help="Optional stratum column (pass empty string to disable)")
    p_cmp.add_argument("--split-policy", default="warn", choices=("warn", "strict"), help="How to handle comparisons on test split")
    p_cmp.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for 95%% CI")
    p_cmp.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")
    p_cmp.add_argument("--out", type=Path, default=None, help="Optional output path for Markdown or JSON report")

    # cmr export
    p_exp = sub.add_parser("export", help="Export CSV/Markdown tables and PNG figures for runs and Optuna studies")
    p_exp.add_argument("--runs", nargs="+", required=True, help="Run directories, eval directories, MLflow run IDs, names, or groups")
    p_exp.add_argument("--out", type=Path, required=True, help="Destination directory (e.g. docs/results/mac-vs-pc/)")
    p_exp.add_argument("--study", default=None, help="Optional Optuna study name for history and importance plots")
    p_exp.add_argument("--storage", type=Path, default=None, help="Optional Optuna SQLite DB path")
    p_exp.add_argument("--title", default="CMR Experiment Report", help="Report title")

    # cmr error-analysis
    p_err = sub.add_parser("error-analysis", help="List the worst slices of a labeled split with GT/prediction overlays and error types")
    p_err.add_argument("--checkpoint", type=Path, required=True, help="U-Net checkpoint path")
    p_err.add_argument("--split-dir", type=Path, default=None, help="Preprocessed slice folder (default: <PREPROCESSED_DIR>/val)")
    p_err.add_argument("--top", type=int, default=20, help="Number of worst slices to plot")
    p_err.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_err.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")

    # cmr report
    p_rep = sub.add_parser("report", help="Write a static HTML experiment report from the MLflow store")
    p_rep.add_argument("--report-config", type=Path, default=Path("configs/report.yaml"), help="Report config YAML")
    p_rep.add_argument("--out", type=Path, default=Path("docs/results/report.html"), help="Output HTML path")

    # cmr analyze-groups
    p_grp = sub.add_parser("analyze-groups", help="Compare AHA 16-segment thickness and WT of each disease group vs NOR (Mann-Whitney U + BH-FDR)")
    p_grp.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory")
    p_grp.add_argument("--split", default="training", choices=("training", "testing"), help="ACDC split (default: training)")
    p_grp.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: outputs/analysis/groups-<split>)")
    p_grp.add_argument("--patients", nargs="+", default=None, help="Optional subset of patient IDs")
    p_grp.add_argument("--no-track", action="store_true", help="Disable MLflow logging")

    # cmr rag build-index|make-cases|run|evaluate|list-models
    p_rag = sub.add_parser("rag", help="Run the controlled RAG report-generation experiment")
    rag_sub = p_rag.add_subparsers(dest="rag_cmd", required=True)

    p_rag_idx = rag_sub.add_parser("build-index", help="Extract, chunk, and index local guideline PDFs into the numpy vector store")
    p_rag_idx.add_argument("--corpus-dir", type=Path, default=None, help="Local guideline corpus folder (default: data/rag/corpus)")
    p_rag_idx.add_argument("--index-dir", type=Path, default=None, help="Vector index persistence folder (default: data/rag/index)")
    p_rag_idx.add_argument("--manifest", type=Path, default=None, help="Optional file listing corpus documents (.txt/.yaml/.json)")
    p_rag_idx.add_argument("--arms-config", type=Path, default=None, help="Path to rag_arms.yaml for default chunk and embedding settings")
    p_rag_idx.add_argument("--embedding-model", default=None, help="Embedding model ID or 'hashing' for offline tests")
    p_rag_idx.add_argument("--embedding-revision", default=None, help="Optional HuggingFace commit revision for the embedding model")
    p_rag_idx.add_argument("--min-tokens", type=int, default=None, help="Minimum chunk tokens (default: config value or 400)")
    p_rag_idx.add_argument("--max-tokens", type=int, default=None, help="Maximum chunk tokens (default: config value or 600)")
    p_rag_idx.add_argument("--overlap-tokens", type=int, default=None, help="Chunk overlap tokens (default: config value or 80)")
    p_rag_idx.add_argument("--overwrite", action="store_true", help="Replace existing vector index before indexing")
    p_rag_idx.add_argument(
        "--embedding-device",
        choices=("cpu", "mps", "cuda"),
        default=None,
        help="Device for the embedding model (default: auto)",
    )

    p_rag_cases = rag_sub.add_parser("make-cases", help="Build de-identified cases.jsonl and local labels.json")
    p_rag_cases.add_argument("--cases-dir", type=Path, default=None, help="Existing directory of predicted case.json folders")
    p_rag_cases.add_argument("--acdc-dir", type=Path, default=None, help="Raw ACDC directory (for Info.cfg labels or running predict)")
    p_rag_cases.add_argument("--split", default="testing", choices=("training", "testing"), help="ACDC split (default: testing)")
    p_rag_cases.add_argument("--checkpoint", type=str, default=None, help="U-Net checkpoint if generating predictions from --acdc-dir")
    p_rag_cases.add_argument("--classifier", type=str, default=None, help="Optional disease classifier joblib")
    p_rag_cases.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: outputs/rag/cases)")
    p_rag_cases.add_argument("--patients", nargs="+", default=None, help="Optional subset of patient IDs")
    p_rag_cases.add_argument("--limit", type=int, default=None, help="Maximum number of cases (e.g. 10 for pilot, 50 for full)")
    p_rag_cases.add_argument("--stratified", action="store_true", help="Stratify selection across ACDC disease groups when limiting")
    p_rag_cases.add_argument("--seed", type=int, default=42, help="Random seed for stratified ordering")
    p_rag_cases.add_argument("--device", default=None, help="Device override if running segmentation")

    p_rag_run = rag_sub.add_parser("run", help="Run one or more RAG experiment arms over de-identified cases.jsonl")
    p_rag_run.add_argument("--arms-config", type=Path, default=None, help="Path to rag_arms.yaml (default: configs/rag_arms.yaml)")
    p_rag_run.add_argument("--arm", nargs="+", required=True, help="Arm IDs from rag_arms.yaml (e.g. A C) or 'all'")
    p_rag_run.add_argument("--cases", type=Path, required=True, help="Path to de-identified cases.jsonl created by make-cases")
    p_rag_run.add_argument(
        "--input-level",
        default="both",
        choices=("measurements_only", "with_classifier", "both"),
        help="Input level(s) to run (default: both)",
    )
    p_rag_run.add_argument("--index-dir", type=Path, default=None, help="Vector index directory (default: data/rag/index)")
    p_rag_run.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSONL runs (default: outputs/rag/runs)")
    p_rag_run.add_argument("--top-k", type=int, default=None, help="Passages retrieved per case for RAG arms (default: config value)")
    p_rag_run.add_argument(
        "--retrieval",
        choices=("v1", "hybrid"),
        default=None,
        help="Retrieval strategy for RAG arms: v1 (default, old) or hybrid (multi-query + BM25). Hybrid writes to <out-dir>_hybrid",
    )
    p_rag_run.add_argument("--queries-config", type=Path, default=None, help="Path to rag_queries.yaml for hybrid retrieval (default: configs/rag_queries.yaml)")
    p_rag_run.add_argument("--limit", type=int, default=None, help="Limit number of cases (e.g. 10 for pilot)")
    p_rag_run.add_argument("--resume", action="store_true", help="Skip cases already completed without error")
    p_rag_run.add_argument("--dry-run", action="store_true", help="Print planned run counts without calling any LLM")

    p_rag_eval = rag_sub.add_parser("evaluate", help="Evaluate arm JSONL outputs and write summary tables and paired tests")
    p_rag_eval.add_argument("--runs-dir", type=Path, required=True, help="Directory containing arm JSONL outputs")
    p_rag_eval.add_argument("--cases", type=Path, required=True, help="Path to de-identified cases.jsonl")
    p_rag_eval.add_argument("--labels", type=Path, default=None, help="Optional local labels.json mapping anon_id to ACDC group")
    p_rag_eval.add_argument("--index-dir", type=Path, default=None, help="Vector index directory (default: data/rag/index)")
    p_rag_eval.add_argument("--gold-retrieval", type=Path, default=None, help="Optional gold question set (.json/.jsonl) for Recall@3")
    p_rag_eval.add_argument("--arms-config", type=Path, default=None, help="Path to rag_arms.yaml (default: configs/rag_arms.yaml)")
    p_rag_eval.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: outputs/rag/eval)")
    p_rag_eval.add_argument("--similarity-threshold", type=float, default=None, help="Similarity threshold for non-RAG citations (default: config value or 0.55)")
    p_rag_eval.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for 95%% CIs")
    p_rag_eval.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")

    p_rag_models = rag_sub.add_parser("list-models", help="List available model IDs from a configured RAG provider")
    p_rag_models.add_argument("--provider", required=True, choices=("gemini", "omlx"), help="Provider to query")
    p_rag_models.add_argument("--arms-config", type=Path, default=None, help="Path to rag_arms.yaml (default: configs/rag_arms.yaml)")
    p_rag_models.add_argument("--base-url", default=None, help="Optional provider base URL override")

    # cmr deid run|check
    p_deid = sub.add_parser("deid", help="De-identify DICOM, NIfTI, image, and text files locally")
    deid_sub = p_deid.add_subparsers(dest="deid_cmd", required=True)

    p_deid_run = deid_sub.add_parser("run", help="Create a de-identified copy of files or folders")
    p_deid_run.add_argument("paths", nargs="+", type=Path, help="Input files or folder trees")
    p_deid_run.add_argument("--out", type=Path, required=True, help="Output directory for de-identified copies")
    p_deid_run.add_argument("--dict", dest="dict_path", type=Path, default=None, help="Optional dictionary file with one name per line")
    p_deid_run.add_argument("--dry-run", action="store_true", help="Scan inputs without writing files or maps")
    p_deid_run.add_argument("--keep-age-bucket", action="store_true", help="Keep DICOM PatientAge as a decade bucket")
    p_deid_run.add_argument("--assume-clean-pixels", action="store_true", help="Hide image pixel text warning in report summary")
    p_deid_run.add_argument("--private-dir", type=Path, default=None, help="Override private salt and id_map folder")

    p_deid_check = deid_sub.add_parser("check", help="Scan files or folders for remaining personal identifiers")
    p_deid_check.add_argument("paths", nargs="+", type=Path, help="Files or folder trees to scan")
    p_deid_check.add_argument("--dict", dest="dict_path", type=Path, default=None, help="Optional dictionary file with one name per line")
    p_deid_check.add_argument("--keep-age-bucket", action="store_true", help="Allow decade-bucket DICOM PatientAge values")

    return parser


def apply_overrides(config: dict, overrides: Sequence[str]) -> dict:
    """Returns a copy of config with each KEY=VALUE override applied (dotted path, YAML value)."""
    import copy

    import yaml

    result = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"--set path {key!r} crosses a non-mapping value")
        node[parts[-1]] = yaml.safe_load(raw)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "deid":
        # Dispatches before get_paths() and load_config(): deid never reads .env.
        return _run_deid_command(args)
    paths = get_paths()
    cfg = load_config(args.config)

    if args.command == "preprocess":
        pre_cfg = cfg.get("preprocess", {})
        acdc_dir = args.acdc_dir or paths.acdc_dir
        out_dir = args.out_dir or paths.preprocessed_dir
        val_fraction = args.val_fraction if args.val_fraction is not None else float(pre_cfg.get("val_fraction", 0.2))
        seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
        preprocess_acdc(
            acdc_dir,
            out_dir,
            val_fraction=val_fraction,
            seed=seed,
            overwrite=args.overwrite,
            target_spacing_xy_mm=float(pre_cfg.get("target_spacing_xy_mm", TARGET_SPACING_XY)),
            target_size=int(pre_cfg.get("target_size", TARGET_SIZE)),
            clip_percentiles=tuple(pre_cfg.get("clip_percentiles", CLIP_PERCENTILES)),
        )
        return 0

    if args.command == "eval-extra":
        from cmr.analysis.eval_extra import evaluate_extra_source

        result = evaluate_extra_source(args.checkpoint, args.extra_dir, vendors=args.vendors, out_dir=args.out_dir, device=args.device, exclude_cases_from=args.exclude_cases_from)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.command == "preprocess-extra":
        pre_cfg = cfg.get("preprocess", {})
        manifest = preprocess_extra_source(
            args.source,
            args.raw_dir,
            args.out_dir,
            overwrite=args.overwrite,
            limit_cases=args.limit_cases,
            target_spacing_xy_mm=float(pre_cfg.get("target_spacing_xy_mm", TARGET_SPACING_XY)),
            target_size=int(pre_cfg.get("target_size", TARGET_SIZE)),
            clip_percentiles=tuple(pre_cfg.get("clip_percentiles", CLIP_PERCENTILES)),
        )
        print(json.dumps(manifest["counts"], indent=2))
        return 0

    if args.command == "train":
        train_cfg = dict(cfg.get("train", {}))
        if args.epochs is not None:
            train_cfg["epochs"] = args.epochs
        if args.batch_size is not None:
            train_cfg["batch_size"] = args.batch_size
        if args.lr is not None:
            train_cfg["lr"] = args.lr
        merged = {**cfg, "train": train_cfg}
        if args.seed is not None:
            merged["seed"] = args.seed
        merged = apply_overrides(merged, args.overrides)
        if args.ablation_step:
            merged["ablation_step"] = args.ablation_step
        device_cfg = get_device_config(args.device)
        if args.seeds:
            payload = train_unet_seeds(
                merged,
                seeds=args.seeds,
                data_dir=args.data_dir or paths.preprocessed_dir,
                runs_dir=args.out_dir or (paths.output_dir / "runs"),
                group_name=args.group or args.name,
                device_cfg=device_cfg,
                limit=args.limit,
                track=not args.no_track,
                local_root=tracking_root(),
                experiment_name=args.experiment,
                evaluate_test=not args.skip_test,
            )
            print(json.dumps(payload, indent=2))
            return 0
        run_dir = train_unet(
            merged,
            data_dir=args.data_dir or paths.preprocessed_dir,
            runs_dir=args.out_dir or (paths.output_dir / "runs"),
            run_name=args.name,
            device_cfg=device_cfg,
            limit=args.limit,
            track=not args.no_track,
            local_root=tracking_root(),
            experiment_name=args.experiment,
            register=args.register,
            register_alias=args.alias,
            group_name=args.group,
            evaluate_test=not args.skip_test,
        )
        print(f"Training complete: {run_dir}")
        return 0

    if args.command == "tune":
        device_cfg = get_device_config(args.device)
        result = tune_unet(
            args.study,
            base_config=cfg,
            tune_config_path=args.tune_config,
            data_dir=args.data_dir or paths.preprocessed_dir,
            runs_dir=args.out_dir or (paths.output_dir / "runs"),
            n_trials=args.trials,
            epochs=args.epochs,
            limit=args.limit,
            storage_path=args.storage,
            best_config_out=args.best_config_out,
            seed=args.seed,
            device_cfg=device_cfg,
            track=not args.no_track,
            local_root=tracking_root(),
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "evaluate":
        infer_cfg = cfg.get("infer", {})
        eval_cfg = cfg.get("evaluate", {})
        dis_cfg = cfg.get("disease", {})
        if args.checkpoint is not None:
            if not _is_model_uri(args.checkpoint) and not Path(args.checkpoint).is_file():
                raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
            ckpt: Path | str = args.checkpoint
        else:
            ckpt = paths.checkpoint_dir / str(infer_cfg.get("default_checkpoint", "unet2d-final-s43.pt"))
        if args.classifier is not None:
            if not _is_model_uri(args.classifier) and not Path(args.classifier).is_file():
                raise FileNotFoundError(f"Classifier not found: {args.classifier}")
            clf_path: Path | str | None = args.classifier
        else:
            default_clf = paths.checkpoint_dir / str(dis_cfg.get("default_classifier", "disease-classifier.joblib"))
            clf_path = default_clf if default_clf.is_file() else None
        split = args.split or str(eval_cfg.get("split", "testing"))
        if args.name is not None:
            eval_name = validate_safe_name(args.name, "eval name")
        else:
            eval_name = time.strftime("eval-%Y%m%d-%H%M%S")
        collision_safe = args.out_dir is None
        out_dir = args.out_dir or (paths.output_dir / "eval" / eval_name)
        device_cfg = get_device_config(args.device)
        summary = evaluate_cohort(
            args.acdc_dir or paths.acdc_dir,
            checkpoint_path=ckpt,
            classifier_path=clf_path,
            out_dir=out_dir,
            split=split,
            patients=args.patients,
            figure_patients=args.figure_patients,
            n_figure_patients=int(eval_cfg.get("n_figure_patients", 3)),
            device_cfg=device_cfg,
            batch_size=args.batch_size or int(infer_cfg.get("batch_size", 8)),
            config=cfg,
            collision_safe=collision_safe,
            track=not args.no_track,
            local_root=tracking_root(),
            experiment_name=args.experiment,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "fit-classifier":
        dis_cfg = cfg.get("disease", {})
        out_path = args.out or (
            paths.checkpoint_dir / str(dis_cfg.get("default_classifier", "disease-classifier.joblib"))
        )
        if args.checkpoint is not None and not _is_model_uri(args.checkpoint) and not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        device_cfg = get_device_config(args.device) if args.checkpoint is not None else None
        result = fit_classifier_pipeline(
            args.acdc_dir or paths.acdc_dir,
            out_path=out_path,
            seed=args.seed if args.seed is not None else int(cfg.get("seed", 42)),
            outer_folds=args.outer_folds or int(dis_cfg.get("outer_folds", 5)),
            inner_folds=args.inner_folds or int(dis_cfg.get("inner_folds", 3)),
            evaluate_test=not args.no_eval_test,
            checkpoint_path=args.checkpoint,
            device_cfg=device_cfg,
            overwrite=args.overwrite,
            track=not args.no_track,
            local_root=tracking_root(),
            experiment_name=args.experiment,
            register=args.register,
            register_alias=args.alias,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "predict":
        infer_cfg = cfg.get("infer", {})
        dis_cfg = cfg.get("disease", {})
        if args.checkpoint is not None:
            if not _is_model_uri(args.checkpoint) and not Path(args.checkpoint).is_file():
                raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
            ckpt_p: Path | str = args.checkpoint
        else:
            ckpt_p = paths.checkpoint_dir / str(infer_cfg.get("default_checkpoint", "unet2d-final-s43.pt"))
        if args.classifier is not None:
            if not _is_model_uri(args.classifier) and not Path(args.classifier).is_file():
                raise FileNotFoundError(f"Classifier not found: {args.classifier}")
            clf_p: Path | str | None = args.classifier
        else:
            default_clf = paths.checkpoint_dir / str(dis_cfg.get("default_classifier", "disease-classifier.joblib"))
            clf_p = default_clf if default_clf.is_file() else None
        acdc_root = args.acdc_dir or paths.acdc_dir
        if is_acdc_case(args.case, acdc_root):
            patient_dir = find_patient_dir(args.case, acdc_root)
            case_name = validate_safe_name(patient_dir.name, "case name")
            case_arg: Path | str = patient_dir
        else:
            if not Path(args.case).exists():
                find_patient_dir(args.case, acdc_root)  # raises the usual error for a bad ID or path
                raise FileNotFoundError("Case not found")
            case_name = validate_safe_name(args.case_id or default_case_id(args.case, dicom=not str(args.case).lower().endswith((".nii", ".nii.gz"))), "case name")
            case_arg = args.case
        out_dir = args.out_dir or (paths.output_dir / "cases" / case_name)
        device_cfg = get_device_config(args.device)
        payload = predict_case(
            case_arg,
            checkpoint_path=ckpt_p,
            classifier_path=clf_p,
            acdc_dir=acdc_root,
            out_dir=out_dir,
            device_cfg=device_cfg,
            batch_size=args.batch_size or int(infer_cfg.get("batch_size", 8)),
            config=cfg,
            series_uid=args.series,
            ed_frame=args.ed,
            es_frame=args.es,
            case_id=case_name if not is_acdc_case(args.case, acdc_root) else None,
            height_cm=args.height_cm,
            weight_kg=args.weight_kg,
            orientation_guard=args.orientation_guard,
        )
        print(f"Predicted {payload['case_id']} -> {out_dir}")
        return 0

    if args.command == "diagnose":
        from cmr.diagnose import DiagnoseInputError, load_diagnose_config, run_diagnose

        infer_cfg = cfg.get("infer", {})
        dis_cfg = cfg.get("disease", {})
        ckpt = args.checkpoint or paths.checkpoint_dir / str(infer_cfg.get("default_checkpoint", "unet2d-final-s43.pt"))
        if not Path(ckpt).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        clf = args.classifier
        if clf is None:
            default_clf = paths.checkpoint_dir / str(dis_cfg.get("default_classifier", "disease-classifier.joblib"))
            clf = default_clf if default_clf.is_file() else None
        try:
            report = run_diagnose(
                args.input,
                args.out,
                height_cm=args.height_cm,
                weight_kg=args.weight_kg,
                checkpoint=ckpt,
                classifier=clf,
                arm=args.arm,
                index_dir=args.index_dir,
                postproc="none" if args.no_postproc else None,
                series_uid=args.series,
                ed_frame=args.ed,
                es_frame=args.es,
                orientation_guard=args.orientation_guard,
                config=load_diagnose_config(args.diagnose_config),
                pipeline_config=cfg,
                device=args.device,
            )
        except DiagnoseInputError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"diagnose {report['case_id']}: {report['status']} -> {args.out}")
        return {"not_reliable": 3, "needs_review": 4, "error": 4}.get(report["status"], 0)

    if args.command == "web":
        from cmr.web import serve

        serve(host=args.host, port=args.port)
        return 0

    if args.command == "tracking":
        t_root = tracking_root()
        if args.tracking_cmd == "status":
            status = tracking_status(
                local_root=t_root,
                env_uri=args.uri,
                tag_prefix="cmr",
            )
            print(json.dumps(status, indent=2))
            return 0
        if args.tracking_cmd == "sync":
            if args.from_store is not None:
                report = import_runs_from_store(
                    args.from_store,
                    dest_root=t_root,
                    source_label=args.source_label,
                    tag_prefix="cmr",
                    dry_run=args.dry_run,
                )
                print(json.dumps(report.to_dict(), indent=2))
                return 0
            remote = args.remote_uri or read_configured_uri(local_root=t_root)
            if not remote:
                raise ValueError(
                    "Pass --from <pulled_mlflow_dir> to import PC runs into the Mac store, or set --remote-uri."
                )
            report = sync_offline_runs(
                local_root=t_root,
                remote_uri=remote,
                tag_prefix="cmr",
                dry_run=args.dry_run,
            )
            print(json.dumps(report.to_dict(), indent=2))
            return 0
        if args.tracking_cmd == "ui":
            return launch_offline_ui(t_root, host=args.host, port=args.port)
        if args.tracking_cmd == "verify-hashes":
            ok, errors = verify_checkpoint_manifest(
                args.manifest,
                args.root,
                allow_empty=not args.require_non_empty,
            )
            print(json.dumps({"ok": ok, "errors": errors}, indent=2))
            return 0 if ok else 1
        if args.tracking_cmd == "check-conflict":
            has_conflict, reasons = check_run_dir_conflict(args.staging_dir, args.dest_dir)
            print(json.dumps({"conflict": has_conflict, "reasons": reasons}, indent=2))
            return 1 if has_conflict else 0
        if args.tracking_cmd == "merge-optuna":
            m_report = merge_optuna_db(
                args.from_db,
                dest_db=args.to_db,
                dest_root=t_root,
                dry_run=args.dry_run,
            )
            print(json.dumps(m_report.to_dict(), indent=2))
            return 0

    if args.command == "report":
        import yaml

        from cmr.tracking.report_html import write_report

        report_cfg = yaml.safe_load(args.report_config.read_text(encoding="utf-8"))
        print(write_report(report_cfg, args.out, local_root=tracking_root()))
        return 0

    if args.command == "error-analysis":
        from cmr.analysis.errors import run_error_analysis

        split_dir = args.split_dir or paths.preprocessed_dir / "val"
        summary = run_error_analysis(args.checkpoint, split_dir, args.out_dir, top=args.top, device=args.device)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return 0

    if args.command == "compare":
        result = compare_runs_or_groups(
            args.ref_a,
            args.ref_b,
            local_root=tracking_root(),
            score_artifact=args.artifact,
            id_cols=args.id_cols,
            metric_cols=args.metrics,
            group_col=args.group_col or None,
            tag_prefix="cmr",
            split_policy=args.split_policy,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        md = format_comparison_markdown(result)
        print(md)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if args.out.suffix.lower() == ".json":
                args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            else:
                args.out.write_text(md + "\n", encoding="utf-8")
        return 0

    if args.command == "export":
        written = export_cmr_report(
            args.runs,
            args.out,
            study_name=args.study,
            optuna_storage=args.storage,
            local_root=tracking_root(),
            title=args.title,
        )
        print(json.dumps(written, indent=2))
        return 0

    if args.command == "analyze-groups":
        out_dir = args.out_dir or (paths.output_dir / "analysis" / f"groups-{args.split}")
        summary = analyze_aha_groups(
            args.acdc_dir or paths.acdc_dir,
            out_dir=out_dir,
            split=args.split,
            patients=args.patients,
            config=cfg,
            track=not args.no_track,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "rag":
        if args.rag_cmd == "build-index":
            from cmr.rag.index import DEFAULT_EMBEDDING_MODEL, build_index
            from cmr.rag.run import load_arms_config

            arms_cfg_path = args.arms_config or (paths.config_dir / "rag_arms.yaml")
            defaults_cfg: dict = {}
            if arms_cfg_path.is_file():
                defaults_cfg = load_arms_config(arms_cfg_path).get("defaults") or {}

            emb_model = args.embedding_model or str(defaults_cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL))
            emb_rev = (
                args.embedding_revision
                if args.embedding_revision is not None
                else (defaults_cfg.get("embedding_revision") if emb_model == defaults_cfg.get("embedding_model") else None)
            )
            min_tokens = args.min_tokens if args.min_tokens is not None else int(defaults_cfg.get("chunk_min_tokens", 400))
            max_tokens = args.max_tokens if args.max_tokens is not None else int(defaults_cfg.get("chunk_max_tokens", 600))
            overlap_tokens = (
                args.overlap_tokens
                if args.overlap_tokens is not None
                else int(defaults_cfg.get("chunk_overlap_tokens", 80))
            )

            summary = build_index(
                args.corpus_dir or (paths.data_dir / "rag" / "corpus"),
                args.index_dir or (paths.data_dir / "rag" / "index"),
                manifest_path=args.manifest,
                embedding_model=emb_model,
                embedding_revision=emb_rev,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                overwrite=args.overwrite,
                drop_references=bool(defaults_cfg.get("drop_references", True)),
                embedding_device=args.embedding_device,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.rag_cmd == "make-cases":
            from cmr.rag.run import make_cases

            summary = make_cases(
                out_dir=args.out_dir or (paths.output_dir / "rag" / "cases"),
                cases_dir=args.cases_dir,
                acdc_dir=args.acdc_dir,
                split=args.split,
                checkpoint_path=args.checkpoint,
                classifier_path=args.classifier,
                patients=args.patients,
                limit=args.limit,
                stratified=args.stratified,
                seed=args.seed,
                device=args.device,
                config=cfg,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.rag_cmd == "run":
            from cmr.rag.prompt import INPUT_LEVELS
            from cmr.rag.run import load_arms_config, run_arm

            arms_cfg_path = args.arms_config or (paths.config_dir / "rag_arms.yaml")
            arms_cfg = load_arms_config(arms_cfg_path)
            selected_arms = list(arms_cfg["arms"].keys()) if args.arm == ["all"] else list(args.arm)
            levels = list(INPUT_LEVELS) if args.input_level == "both" else [args.input_level]
            retrieval_cfg = None
            if args.queries_config is not None:
                from cmr.rag.retrieve import RetrievalConfig

                retrieval_cfg = RetrievalConfig.from_yaml(args.queries_config)
            results = []
            for arm_name in selected_arms:
                for level in levels:
                    res = run_arm(
                        arm_name,
                        args.cases,
                        out_dir=args.out_dir or (paths.output_dir / "rag" / "runs"),
                        arms_config=arms_cfg,
                        input_level=level,
                        index_dir=args.index_dir or (paths.data_dir / "rag" / "index"),
                        top_k=args.top_k,
                        limit=args.limit,
                        resume=args.resume,
                        dry_run=args.dry_run,
                        retrieval=args.retrieval,
                        retrieval_config=retrieval_cfg,
                    )
                    results.append(res)
            print(json.dumps(results, indent=2, ensure_ascii=False))
            return 0

        if args.rag_cmd == "evaluate":
            from cmr.rag.evaluate import evaluate_experiment
            from cmr.rag.run import load_arms_config

            arms_cfg_path = args.arms_config or (paths.config_dir / "rag_arms.yaml")
            defaults_cfg = {}
            if arms_cfg_path.is_file():
                defaults_cfg = load_arms_config(arms_cfg_path).get("defaults") or {}
            sim_threshold = (
                args.similarity_threshold
                if args.similarity_threshold is not None
                else float(defaults_cfg.get("citation_similarity_threshold", 0.55))
            )

            summary = evaluate_experiment(
                args.runs_dir,
                args.cases,
                out_dir=args.out_dir or (paths.output_dir / "rag" / "eval"),
                labels_path=args.labels,
                index_dir=args.index_dir or (paths.data_dir / "rag" / "index"),
                gold_retrieval_path=args.gold_retrieval,
                arms_config_path=arms_cfg_path,
                similarity_threshold=sim_threshold,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.rag_cmd == "list-models":
            from cmr.rag.clients import list_provider_models
            from cmr.rag.run import load_arms_config

            arms_cfg_path = args.arms_config or (paths.config_dir / "rag_arms.yaml")
            arms_cfg = load_arms_config(arms_cfg_path) if arms_cfg_path.is_file() else {}
            models = list_provider_models(
                args.provider,
                arms_cfg.get("providers") or {},
                arms_cfg.get("defaults") or {},
                base_url=args.base_url,
            )
            print(json.dumps(models, indent=2, ensure_ascii=False))
            return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


def _run_deid_command(args: argparse.Namespace) -> int:
    """Runs cmr deid. Prints only fixed error codes, never a path or a traceback."""
    from cmr.deid.run import DeidUsageError, check_paths, run_deid

    try:
        if args.deid_cmd == "run":
            # None selects the default private folder of run_deid (one source of truth).
            private_dir = args.private_dir
            code, report = run_deid(
                args.paths,
                args.out,
                dict_path=args.dict_path,
                dry_run=args.dry_run,
                keep_age_bucket=args.keep_age_bucket,
                assume_clean_pixels=args.assume_clean_pixels,
                private_dir=private_dir,
            )
            print(json.dumps(report.to_dict()["summary"], indent=2))
            return code
        code, summary = check_paths(
            args.paths,
            dict_path=args.dict_path,
            keep_age_bucket=args.keep_age_bucket,
        )
        print(json.dumps(summary, indent=2))
        if args.dict_path is None:
            print(
                "note: no --dict given; name check covers labels, name columns, and DICOM "
                "PatientName only. 0 hits do not prove that all names are gone.",
                file=sys.stderr,
            )
        return code
    except DeidUsageError as exc:
        print(f"error: {exc.code}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print("輸入路徑或字典檔不存在。", file=sys.stderr)
        return 2
    except Exception:
        # The exception text can hold an original value or path, so do not print it.
        print("error: internal_error", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
