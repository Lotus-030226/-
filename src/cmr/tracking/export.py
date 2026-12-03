"""Generic export utilities for CSV tables, Markdown tables, and static figures."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import re
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ("#4F6D8F", "#B5694F", "#4E8A6E", "#8A6399", "#C29B38", "#3B8EA5")
INK = "#333333"
GRID = "#E4E4E4"

PLOT_RC = {
    "font.size": 10.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
}


def _collect_fieldnames(rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None) -> list[str]:
    if fieldnames is not None:
        return list(fieldnames)
    ordered: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                ordered.append(key)
    return ordered


def _format_cell(val: Any, float_fmt: str = ".4f") -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return "" if not math.isfinite(fval) else format(fval, float_fmt)
    return str(val)


def write_csv_table(
    rows: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a list of dicts to CSV, keeping missing values empty."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = _collect_fieldnames(rows, fieldnames)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {
                col: (
                    ""
                    if row.get(col) is None
                    or (isinstance(row.get(col), (float, np.floating)) and not math.isfinite(float(row[col])))
                    else row.get(col)
                )
                for col in cols
            }
            writer.writerow(clean)
    return dest


def write_markdown_table(
    rows: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    title: str | None = None,
    fieldnames: Sequence[str] | None = None,
    float_fmt: str = ".4f",
) -> Path:
    """Write a list of dicts to a GitHub-flavored Markdown table."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = _collect_fieldnames(rows, fieldnames)
    lines: list[str] = []
    if title:
        lines.extend([f"# {title}", ""])
    if cols:
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join("---" for _ in cols) + " |")
        for row in rows:
            cells = [_format_cell(row.get(col), float_fmt=float_fmt).replace("|", "\\|") for col in cols]
            lines.append("| " + " | ".join(cells) + " |")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def plot_multi_run_curves(
    run_histories: dict[str, dict[str, Sequence[float]]],
    metrics: Sequence[str],
    out_path: Path | str,
    *,
    step_key: str = "epoch",
    title: str = "Training Curves",
) -> Path:
    """Plot multiple runs overlaid across one panel per metric."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    metric_list = [m for m in metrics if any(m in hist for hist in run_histories.values())]
    if not run_histories or not metric_list:
        return dest

    ncols = min(2, len(metric_list))
    nrows = math.ceil(len(metric_list) / ncols)
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(6.0 * ncols, 4.0 * nrows), squeeze=False
        )
        for ax_idx, metric in enumerate(metric_list):
            ax = axes[ax_idx // ncols][ax_idx % ncols]
            for run_idx, (run_label, hist) in enumerate(run_histories.items()):
                if metric not in hist:
                    continue
                ys = np.asarray(hist[metric], dtype=float)
                xs = (
                    np.asarray(hist[step_key], dtype=float)
                    if step_key in hist and len(hist[step_key]) == len(ys)
                    else np.arange(1, len(ys) + 1, dtype=float)
                )
                color = PALETTE[run_idx % len(PALETTE)]
                ax.plot(xs, ys, label=run_label, color=color, linewidth=1.8)
            ax.set_title(metric, loc="left")
            ax.set_xlabel(step_key.capitalize())
            ax.set_ylabel(metric)
            ax.legend(loc="best", fontsize=8.5)
        for extra in range(len(metric_list), nrows * ncols):
            axes[extra // ncols][extra % ncols].axis("off")
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        plt.close(fig)
    return dest


def plot_score_boxplot(
    scores_by_label: dict[str, Sequence[float]],
    out_path: Path | str,
    *,
    ylabel: str = "Score",
    title: str = "Per-Sample Score Distribution",
) -> Path:
    """Plot side-by-side box plots with overlaid sample points."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    labels = list(scores_by_label.keys())
    series = [
        [float(v) for v in scores_by_label[lbl] if v is not None and math.isfinite(float(v))]
        for lbl in labels
    ]
    non_empty = [(lbl, vals) for lbl, vals in zip(labels, series) if vals]
    if not non_empty:
        return dest

    plot_labels = [p[0] for p in non_empty]
    plot_data = [p[1] for p in non_empty]
    rng = np.random.default_rng(0)

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(max(6.2, 1.5 * len(plot_labels) + 1.5), 4.6))
        bp = ax.boxplot(
            plot_data,
            tick_labels=plot_labels,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 1.6},
        )
        for idx, patch in enumerate(bp["boxes"]):
            color = PALETTE[idx % len(PALETTE)]
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)
        for idx, vals in enumerate(plot_data, 1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            color = PALETTE[(idx - 1) % len(PALETTE)]
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=16, alpha=0.65, color=color)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if len(plot_labels) > 4:
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        plt.close(fig)
    return dest


def plot_feature_distributions(
    records: Sequence[dict[str, Any]],
    feature_cols: Sequence[str],
    group_col: str,
    out_path: Path | str,
    *,
    class_order: Sequence[str] | None = None,
    title: str = "Feature Distribution by Class",
) -> Path:
    """Plot multi-panel feature distributions grouped by class label."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not records or not feature_cols:
        return dest

    classes = (
        list(class_order)
        if class_order is not None
        else sorted({str(r[group_col]) for r in records if r.get(group_col) is not None})
    )
    if not classes:
        return dest

    ncols = min(3, len(feature_cols))
    nrows = math.ceil(len(feature_cols) / ncols)
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows), squeeze=False
        )
        for idx, feat in enumerate(feature_cols):
            ax = axes[idx // ncols][idx % ncols]
            grouped: list[list[float]] = []
            for cls in classes:
                vals: list[float] = []
                for r in records:
                    if str(r.get(group_col)) != cls:
                        continue
                    raw = r.get(feat)
                    if raw is None or raw == "" or isinstance(raw, bool):
                        continue
                    try:
                        fval = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fval):
                        vals.append(fval)
                grouped.append(vals)
            if any(grouped):
                bp = ax.boxplot(
                    grouped,
                    tick_labels=classes,
                    patch_artist=True,
                    medianprops={"color": INK, "linewidth": 1.4},
                )
                for c_idx, patch in enumerate(bp["boxes"]):
                    color = PALETTE[c_idx % len(PALETTE)]
                    patch.set_facecolor(color)
                    patch.set_alpha(0.35)
                    patch.set_edgecolor(color)
            ax.set_title(feat, fontsize=10)
            ax.tick_params(axis="x", rotation=20)
        for extra in range(len(feature_cols), nrows * ncols):
            axes[extra // ncols][extra % ncols].axis("off")
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(dest, dpi=160)
        plt.close(fig)
    return dest


def plot_optuna_history(
    study: Any,
    out_path: Path | str,
    *,
    title: str = "Optimization History",
) -> Path:
    """Plot Optuna trial objective values and running best curve with matplotlib."""
    import optuna

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    complete = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    if not complete:
        return dest

    nums = [t.number for t in complete]
    vals = [float(t.value) for t in complete]
    maximize = str(getattr(study, "direction", "")).upper().endswith("MAXIMIZE")
    best_curve: list[float] = []
    current = vals[0]
    for v in vals:
        current = max(current, v) if maximize else min(current, v)
        best_curve.append(current)

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.scatter(nums, vals, color=PALETTE[0], s=32, alpha=0.8, label="Trial value")
        ax.plot(nums, best_curve, color=PALETTE[1], linewidth=2.0, label="Best so far")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Objective value")
        ax.set_title(title)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        plt.close(fig)
    return dest


def plot_optuna_importance(
    study: Any,
    out_path: Path | str,
    *,
    title: str = "Hyperparameter Importance",
) -> Path:
    """Plot Optuna parameter importances as a horizontal bar chart."""
    import optuna

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        importances = optuna.importance.get_param_importances(study)
    except Exception:
        importances = {}

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        if importances:
            items = sorted(importances.items(), key=lambda kv: kv[1])
            names = [k for k, _ in items]
            scores = [float(v) for _, v in items]
            ax.barh(names, scores, color=PALETTE[0], alpha=0.85)
            ax.set_xlabel("Importance")
        else:
            ax.text(
                0.5,
                0.5,
                "Insufficient completed trials for importance estimate",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.axis("off")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        plt.close(fig)
    return dest


_UNSAFE_FILE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_filename_component(name: str, *, fallback: str = "item") -> str:
    """Convert an arbitrary run or table label into a safe single filename token."""
    cleaned = _UNSAFE_FILE_CHARS_RE.sub("_", str(name)).strip("_")
    return cleaned or fallback


def export_report(
    runs: Sequence[dict[str, Any]],
    out_dir: Path | str,
    *,
    run_histories: dict[str, dict[str, Sequence[float]]] | None = None,
    curves_metrics: Sequence[str] | None = None,
    score_distributions: dict[str, Sequence[float]] | None = None,
    score_ylabel: str = "Score",
    score_title: str = "Per-Sample Score Distribution",
    feature_records: Sequence[dict[str, Any]] | None = None,
    feature_cols: Sequence[str] | None = None,
    feature_group_col: str | None = None,
    feature_class_order: Sequence[str] | None = None,
    optuna_study: Any | None = None,
    extra_tables: dict[str, Sequence[dict[str, Any]]] | None = None,
    report_title: str = "Experiment Summary",
) -> dict[str, Path]:
    """Export summary CSV/Markdown tables and static figures into out_dir."""
    dest_dir = Path(out_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if runs:
        written["summary_csv"] = write_csv_table(runs, dest_dir / "summary.csv")
        written["summary_md"] = write_markdown_table(
            runs, dest_dir / "summary.md", title=report_title
        )

    for name, table_rows in (extra_tables or {}).items():
        if table_rows:
            safe_name = sanitize_filename_component(name, fallback="table")
            csv_dest = (dest_dir / f"{safe_name}.csv").resolve()
            md_dest = (dest_dir / f"{safe_name}.md").resolve()
            if not csv_dest.is_relative_to(dest_dir) or not md_dest.is_relative_to(dest_dir):
                raise ValueError(f"Unsafe extra table name: {name!r}")
            written[f"{safe_name}_csv"] = write_csv_table(table_rows, csv_dest)
            written[f"{safe_name}_md"] = write_markdown_table(
                table_rows, md_dest, title=safe_name.replace("_", " ").title()
            )

    if run_histories and curves_metrics:
        p = plot_multi_run_curves(
            run_histories, curves_metrics, dest_dir / "training_curves.png"
        )
        if p.is_file():
            written["training_curves"] = p

    if score_distributions:
        p = plot_score_boxplot(
            score_distributions,
            dest_dir / "score_boxplot.png",
            ylabel=score_ylabel,
            title=score_title,
        )
        if p.is_file():
            written["score_boxplot"] = p

    if feature_records and feature_cols and feature_group_col:
        p = plot_feature_distributions(
            feature_records,
            feature_cols,
            feature_group_col,
            dest_dir / "class_feature_distribution.png",
            class_order=feature_class_order,
        )
        if p.is_file():
            written["class_feature_distribution"] = p

    if optuna_study is not None:
        p_hist = plot_optuna_history(optuna_study, dest_dir / "optuna_history.png")
        if p_hist.is_file():
            written["optuna_history"] = p_hist
        p_imp = plot_optuna_importance(optuna_study, dest_dir / "optuna_importance.png")
        if p_imp.is_file():
            written["optuna_importance"] = p_imp

    return written
