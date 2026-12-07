"""Project-layer report export (CSV/Markdown tables and figures) for cmr export."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Sequence

from cmr.clinical.metrics import CLASSES, paired_metric_errors
from cmr.paths import tracking_root
from cmr.tracking import (
    aggregate_seed_metrics,
    export_report,
    resolve_tracking_uri,
    sanitize_filename_component,
    sqlite_uri_for_path,
)
from cmr.viz.figures import plot_clinical_agreement, plot_confusion_matrix

REPORT_CURVE_METRICS = (
    "train_loss",
    "val_loss",
    "train_dice",
    "val_dice",
    "val_miou",
    "lr",
)

CLASS_PLOT_FEATURES = (
    "gt_lv_edv_ml",
    "gt_lv_ef_pct",
    "gt_rv_edv_ml",
    "gt_rv_ef_pct",
    "gt_lv_mass_ed_g",
    "gt_ed_segment_median_mm",
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _read_history_csv(path: Path) -> dict[str, list[float]]:
    rows = _read_csv(path)
    if not rows:
        return {}
    out: dict[str, list[float]] = {}
    for key in rows[0]:
        vals: list[float] = []
        ok = True
        for row in rows:
            fv = _to_float(row.get(key))
            if fv is None:
                ok = False
                break
            vals.append(fv)
        if ok and vals:
            out[key] = vals
    return out


def _load_local_dir_bundle(folder: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "label": folder.name,
        "summary_row": {"run": folder.name, "source": str(folder)},
        "history": None,
        "dice_by_struct": {},
        "clin_rows": [],
        "dis_rows": [],
        "eval_summary": None,
        "agreement_png": None,
        "confusion_png": None,
    }
    hist_path = folder / "history.csv"
    if hist_path.is_file():
        bundle["history"] = _read_history_csv(hist_path)

    metrics_path = folder / "metrics.json"
    if metrics_path.is_file():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        timing = m.get("timing") or {}
        rt = m.get("runtime") or {}
        bundle["summary_row"].update(
            {
                "group": m.get("group_name"),
                "device": m.get("device"),
                "batch_size": rt.get("batch_size"),
                "num_workers": rt.get("num_workers"),
                "pin_memory": rt.get("pin_memory"),
                "amp_dtype": rt.get("amp_dtype"),
                "compile": rt.get("compile"),
                "best_epoch": m.get("best_epoch"),
                "best_val_dice": m.get("best_val_dice"),
                "total_seconds": timing.get("total_seconds"),
                "first_epoch_seconds": timing.get("first_epoch_seconds"),
                "mean_epoch_seconds": timing.get("mean_epoch_seconds"),
                "mean_data_wait_seconds": timing.get("mean_data_wait_seconds"),
                "mean_compute_seconds": timing.get("mean_compute_seconds"),
                "mean_slices_per_second": timing.get("mean_slices_per_second"),
                "peak_memory_mb": m.get("peak_memory_mb"),
                "test_global_dice": (m.get("test") or {}).get("mean_dice"),
            }
        )

    eval_summary_path = folder / "summary.json"
    if eval_summary_path.is_file():
        ev = json.loads(eval_summary_path.read_text(encoding="utf-8"))
        bundle["eval_summary"] = ev
        seg = ev.get("segmentation") or {}
        gd = seg.get("global_dice") or {}
        pvd = seg.get("per_volume_dice") or {}
        dis_u = (ev.get("disease") or {}).get("unet") or {}
        bundle["summary_row"].update(
            {
                "split": ev.get("split"),
                "n_patients": ev.get("n_patients"),
                "global_dice_mean": gd.get("mean"),
                "global_dice_RV": gd.get("RV"),
                "global_dice_MYO": gd.get("MYO"),
                "global_dice_LV": gd.get("LV"),
                "per_volume_dice_mean": seg.get("per_volume_mean_dice"),
                "per_volume_dice_RV": pvd.get("RV"),
                "per_volume_dice_MYO": pvd.get("MYO"),
                "per_volume_dice_LV": pvd.get("LV"),
                "aha_ed_mae_mm": (ev.get("aha") or {}).get("ed_regional_thickness_mae_mm"),
                "disease_accuracy": dis_u.get("accuracy"),
                "disease_macro_f1": dis_u.get("macro_f1"),
                "inference_s_per_patient": (ev.get("inference_time_per_patient_seconds") or {}).get("mean"),
            }
        )

    seg_csv = folder / "segmentation_metrics.csv"
    if seg_csv.is_file():
        seg_rows = _read_csv(seg_csv)
        for struct in ("RV", "MYO", "LV"):
            vals = [
                fv
                for r in seg_rows
                if r.get("structure") == struct and (fv := _to_float(r.get("dice"))) is not None
            ]
            if vals:
                bundle["dice_by_struct"][struct] = vals

    clin_csv = folder / "clinical_metrics.csv"
    if clin_csv.is_file():
        bundle["clin_rows"] = _read_csv(clin_csv)

    dis_csv = folder / "disease_candidates.csv"
    if dis_csv.is_file():
        bundle["dis_rows"] = _read_csv(dis_csv)

    if (folder / "figures" / "agreement.png").is_file():
        bundle["agreement_png"] = folder / "figures" / "agreement.png"
    if (folder / "figures" / "confusion.png").is_file():
        bundle["confusion_png"] = folder / "figures" / "confusion.png"

    return bundle


def _load_mlflow_ref(
    ref: str,
    *,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
) -> list[dict[str, Any]]:
    from mlflow.tracking import MlflowClient

    target = resolve_tracking_uri(env_uri=tracking_uri, local_root=local_root or tracking_root())
    client = MlflowClient(tracking_uri=target.uri)

    matched: list[Any] = []
    is_group = False
    try:
        matched = [client.get_run(ref)]
    except Exception:
        all_runs: list[Any] = []
        for exp in client.search_experiments():
            token: str | None = None
            while True:
                page = client.search_runs([exp.experiment_id], max_results=1000, page_token=token)
                all_runs.extend(page)
                token = getattr(page, "token", None)
                if not token:
                    break
        group_runs = [
            r
            for r in all_runs
            if r.data.tags.get("cmr.group") == ref and r.data.tags.get("cmr.group_role") != "parent"
        ]
        if group_runs:
            matched = group_runs
            is_group = True
        else:
            matched = [
                r
                for r in all_runs
                if r.data.tags.get("mlflow.runName") == ref
                or getattr(r.info, "run_name", None) == ref
            ][:1]

    if not matched:
        raise FileNotFoundError(f"Run or group not found: {ref!r}")

    bundles: list[dict[str, Any]] = []
    for run in matched:
        rid = run.info.run_id
        rname = run.data.tags.get("mlflow.runName") or getattr(run.info, "run_name", None) or rid[:8]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            try:
                if client.list_artifacts(rid):
                    client.download_artifacts(rid, "", dst_path=str(tmp_dir))
            except Exception:
                pass
            b = _load_local_dir_bundle(tmp_dir)
            b["label"] = rname
            b["summary_row"]["run"] = rname
            b["summary_row"]["mlflow_run_id"] = rid
            b["summary_row"]["source"] = target.uri
            b["summary_row"]["group"] = ref if is_group else run.data.tags.get("cmr.group")
            for k, v in sorted(run.data.metrics.items()):
                if k not in b["summary_row"]:
                    b["summary_row"][k] = v
            # Re-fetches history from MLflow metric history if history.csv was absent.
            if b["history"] is None:
                hist: dict[str, list[float]] = {}
                key_map = {
                    "train/loss": "train_loss",
                    "val/loss": "val_loss",
                    "train/global_dice": "train_dice",
                    "val/global_dice": "val_dice",
                    "val/miou": "val_miou",
                    "lr": "lr",
                }
                for mkey, short in key_map.items():
                    if mkey in run.data.metrics:
                        pts = sorted(client.get_metric_history(rid, mkey), key=lambda p: p.step)
                        if len(pts) >= 1:
                            hist[short] = [float(p.value) for p in pts]
                            hist.setdefault("epoch", [float(p.step) for p in pts])
                if hist:
                    b["history"] = hist
            # Drops temp paths before temp directory is cleaned up.
            b["agreement_png"] = None
            b["confusion_png"] = None
            bundles.append(b)
    return bundles


def export_cmr_report(
    run_refs: Sequence[str],
    out_dir: Path | str,
    *,
    study_name: str | None = None,
    optuna_storage: Path | str | None = None,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    title: str = "CMR Experiment Report",
) -> dict[str, str]:
    """Exports CSV/Markdown summary tables and publication figures for runs/evals/studies."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    root = Path(local_root).resolve() if local_root is not None else tracking_root()

    bundles: list[dict[str, Any]] = []
    for ref in run_refs:
        p = Path(ref)
        if p.is_dir():
            bundles.append(_load_local_dir_bundle(p))
        else:
            bundles.extend(_load_mlflow_ref(ref, tracking_uri=tracking_uri, local_root=root))

    summary_rows = [b["summary_row"] for b in bundles]
    run_histories: dict[str, dict[str, Sequence[float]]] = {}
    score_distributions: dict[str, Sequence[float]] = {}
    joined_feature_rows: list[dict[str, Any]] = []

    for b in bundles:
        lbl = b["label"]
        if b["history"]:
            run_histories[lbl] = b["history"]
        for struct, vals in b["dice_by_struct"].items():
            score_distributions[f"{lbl} ({struct})"] = vals

        if b["clin_rows"] and b["dis_rows"]:
            group_by_case = {
                r["case_id"]: r.get("dataset_label_FOR_EVALUATION")
                for r in b["dis_rows"]
                if r.get("case_id") and r.get("dataset_label_FOR_EVALUATION")
            }
            for crow in b["clin_rows"]:
                cid = crow.get("case_id")
                if cid in group_by_case:
                    joined_feature_rows.append({**crow, "group": group_by_case[cid]})

    # Builds group mean ± SD table when seed groups exist.
    extra_tables: dict[str, list[dict[str, Any]]] = {}
    groups_map: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        grp = row.get("group")
        if grp:
            groups_map.setdefault(str(grp), []).append(row)
    if groups_map:
        group_rows: list[dict[str, Any]] = []
        for grp, rows in sorted(groups_map.items()):
            numeric_dicts = [
                {k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                for r in rows
            ]
            agg = aggregate_seed_metrics(numeric_dicts)
            entry: dict[str, Any] = {"group": grp, "n_seeds": len(rows)}
            for k, stats_dict in agg.items():
                if stats_dict["formatted"] is not None:
                    entry[k] = stats_dict["formatted"]
            group_rows.append(entry)
        extra_tables["seed_groups"] = group_rows

    optuna_study = None
    if study_name:
        import optuna

        db_path = (
            Path(optuna_storage)
            if optuna_storage is not None
            else root / "outputs" / "optuna" / "optuna.db"
        )
        optuna_study = optuna.load_study(
            study_name=study_name,
            storage=sqlite_uri_for_path(db_path),
        )

    avail_feature_cols = [
        col
        for col in CLASS_PLOT_FEATURES
        if any(_to_float(r.get(col)) is not None for r in joined_feature_rows)
    ]

    written = export_report(
        summary_rows,
        dest,
        run_histories=run_histories or None,
        curves_metrics=REPORT_CURVE_METRICS,
        score_distributions=score_distributions or None,
        score_ylabel="Per-volume Dice",
        score_title="Per-Volume Dice Distribution",
        feature_records=joined_feature_rows or None,
        feature_cols=avail_feature_cols or None,
        feature_group_col="group" if avail_feature_cols else None,
        feature_class_order=CLASSES,
        optuna_study=optuna_study,
        extra_tables=extra_tables or None,
        report_title=title,
    )

    # Generates or copies clinical agreement and confusion matrix figures from evaluation bundles.
    dest_resolved = dest.resolve()
    used_suffixes: dict[str, int] = {}
    for b in bundles:
        if len(bundles) == 1:
            suffix = ""
        else:
            token = sanitize_filename_component(b["label"], fallback="run")
            count = used_suffixes.get(token, 0) + 1
            used_suffixes[token] = count
            suffix = f"_{token}" if count == 1 else f"_{token}_{count}"

        if b["agreement_png"] and Path(b["agreement_png"]).is_file():
            dst = (dest_resolved / f"clinical_agreement{suffix}.png").resolve()
            if not dst.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe figure path for run {b['label']!r}")
            shutil.copy2(b["agreement_png"], dst)
            written[f"clinical_agreement{suffix}"] = dst
        elif b["clin_rows"]:
            gt_map: dict[str, dict[str, float | None]] = {}
            pred_map: dict[str, dict[str, float | None]] = {}
            for r in b["clin_rows"]:
                cid = r.get("case_id")
                if not cid:
                    continue
                gt_map[cid] = {
                    m: _to_float(r.get(f"gt_{m}"))
                    for m in ("lv_edv_ml", "rv_edv_ml", "lv_ef_pct", "rv_ef_pct")
                }
                pred_map[cid] = {
                    m: _to_float(r.get(f"unet_{m}"))
                    for m in ("lv_edv_ml", "rv_edv_ml", "lv_ef_pct", "rv_ef_pct")
                }
            pe = paired_metric_errors(
                gt_map, pred_map, ("lv_edv_ml", "rv_edv_ml", "lv_ef_pct", "rv_ef_pct")
            )
            dst = (dest_resolved / f"clinical_agreement{suffix}.png").resolve()
            if not dst.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe figure path for run {b['label']!r}")
            plot_clinical_agreement(pe, dst)
            written[f"clinical_agreement{suffix}"] = dst

        if b["confusion_png"] and Path(b["confusion_png"]).is_file():
            dst = (dest_resolved / f"confusion_matrices{suffix}.png").resolve()
            if not dst.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe figure path for run {b['label']!r}")
            shutil.copy2(b["confusion_png"], dst)
            written[f"confusion_matrices{suffix}"] = dst
        elif b["eval_summary"]:
            dis = b["eval_summary"].get("disease") or {}
            gt_d, unet_d = dis.get("gt"), dis.get("unet")
            if isinstance(unet_d, dict) and unet_d.get("confusion_matrix"):
                dst = (dest_resolved / f"confusion_matrices{suffix}.png").resolve()
                if not dst.is_relative_to(dest_resolved):
                    raise ValueError(f"Unsafe figure path for run {b['label']!r}")
                plot_confusion_matrix(
                    unet_d["confusion_matrix"],
                    CLASSES,
                    dst,
                    gt_cm=gt_d.get("confusion_matrix") if isinstance(gt_d, dict) else None,
                )
                written[f"confusion_matrices{suffix}"] = dst

    return {k: str(v) for k, v in written.items()}
