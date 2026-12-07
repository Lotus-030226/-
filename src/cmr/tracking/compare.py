"""Compares runs and seed groups statistically on per-sample score tables."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
from scipy import stats

from .groups import aggregate_seed_metrics
from .store import resolve_tracking_uri


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Computes paired bootstrap confidence interval of mean(b - a) with isolated RNG."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or len(arr_a) < 2:
        return None, None
    diffs = arr_b - arr_a
    if np.allclose(diffs, 0.0):
        return 0.0, 0.0
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(diffs), size=(int(n_boot), len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def paired_wilcoxon_comparison(
    scores_a: dict[str, float | None],
    scores_b: dict[str, float | None],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Runs paired Wilcoxon signed-rank test and bootstrap 95% CI on aligned sample scores."""
    shared_ids = sorted(set(scores_a) & set(scores_b))
    a_vals: list[float] = []
    b_vals: list[float] = []
    for sample_id in shared_ids:
        va = scores_a.get(sample_id)
        vb = scores_b.get(sample_id)
        if va is None or vb is None or isinstance(va, bool) or isinstance(vb, bool):
            continue
        fa, fb = float(va), float(vb)
        if math.isfinite(fa) and math.isfinite(fb):
            a_vals.append(fa)
            b_vals.append(fb)

    n = len(a_vals)
    if n == 0:
        return {
            "n_paired": 0,
            "mean_a": None,
            "sd_a": None,
            "mean_b": None,
            "sd_b": None,
            "mean_diff": None,
            "median_diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "wilcoxon_stat": None,
            "p_value": None,
        }

    arr_a = np.asarray(a_vals, dtype=float)
    arr_b = np.asarray(b_vals, dtype=float)
    diffs = arr_b - arr_a

    sd_a = float(np.std(arr_a, ddof=1)) if n > 1 else None
    sd_b = float(np.std(arr_b, ddof=1)) if n > 1 else None
    ci_lo, ci_hi = bootstrap_diff_ci(arr_a, arr_b, n_boot=n_boot, alpha=alpha, seed=seed)

    wilcoxon_stat: float | None = None
    p_value: float | None = None
    if n >= 2:
        if np.allclose(diffs, 0.0):
            wilcoxon_stat = 0.0
            p_value = 1.0
        else:
            try:
                res = stats.wilcoxon(arr_b, arr_a, zero_method="wilcox", alternative="two-sided")
                wilcoxon_stat = float(res.statistic)
                p_value = float(res.pvalue)
            except ValueError:
                wilcoxon_stat = None
                p_value = None

    return {
        "n_paired": n,
        "mean_a": float(np.mean(arr_a)),
        "sd_a": sd_a,
        "mean_b": float(np.mean(arr_b)),
        "sd_b": sd_b,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "wilcoxon_stat": wilcoxon_stat,
        "p_value": p_value,
    }


def _row_id(row: dict[str, Any], id_cols: Sequence[str]) -> str:
    return "|".join(str(row.get(col, "")) for col in id_cols)


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def compare_score_tables(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    id_cols: Sequence[str],
    metric_cols: Sequence[str],
    group_col: str | None = None,
    label_a: str = "A",
    label_b: str = "B",
    n_boot: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compares two per-sample score tables using paired Wilcoxon and bootstrap 95% CI."""
    strata: list[tuple[str, Sequence[dict[str, Any]], Sequence[dict[str, Any]]]] = [
        ("overall", rows_a, rows_b)
    ]
    if group_col:
        groups = sorted(
            {
                str(r[group_col])
                for r in (*rows_a, *rows_b)
                if group_col in r and r[group_col] not in (None, "")
            }
        )
        for grp in groups:
            strata.append(
                (
                    grp,
                    [r for r in rows_a if str(r.get(group_col)) == grp],
                    [r for r in rows_b if str(r.get(group_col)) == grp],
                )
            )

    results: list[dict[str, Any]] = []
    for stratum, sub_a, sub_b in strata:
        for metric in metric_cols:
            map_a = {_row_id(r, id_cols): _to_float_or_none(r.get(metric)) for r in sub_a}
            map_b = {_row_id(r, id_cols): _to_float_or_none(r.get(metric)) for r in sub_b}
            comp = paired_wilcoxon_comparison(map_a, map_b, n_boot=n_boot, seed=seed)
            results.append(
                {
                    "stratum": stratum,
                    "metric": metric,
                    "label_a": label_a,
                    "label_b": label_b,
                    **comp,
                }
            )
    return results


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _average_sample_tables(
    tables: Sequence[list[dict[str, Any]]],
    id_cols: Sequence[str],
    metric_cols: Sequence[str],
    group_col: str | None = None,
) -> list[dict[str, Any]]:
    """Averages per-sample score rows across repeated seeds for each sample ID."""
    if not tables:
        return []
    if len(tables) == 1:
        return tables[0]

    buckets: dict[str, dict[str, Any]] = {}
    for table in tables:
        for row in table:
            rid = _row_id(row, id_cols)
            if rid not in buckets:
                meta = {col: row.get(col) for col in id_cols}
                if group_col and group_col in row:
                    meta[group_col] = row[group_col]
                buckets[rid] = {"meta": meta, "vals": {m: [] for m in metric_cols}}
            for m in metric_cols:
                val = _to_float_or_none(row.get(m))
                if val is not None:
                    buckets[rid]["vals"][m].append(val)

    averaged: list[dict[str, Any]] = []
    for rid in sorted(buckets):
        entry = buckets[rid]
        out = dict(entry["meta"])
        for m in metric_cols:
            vals = entry["vals"][m]
            out[m] = float(np.mean(vals)) if vals else None
        averaged.append(out)
    return averaged


def _load_reference(
    ref: str,
    *,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    env_file: Path | str | None = None,
    score_artifact: str | None = None,
    id_cols: Sequence[str] = ("sample_id",),
    metric_cols: Sequence[str] | None = None,
    group_col: str | None = None,
    tag_prefix: str = "exp",
) -> dict[str, Any]:
    """Loads run metrics, split info, and per-sample score rows from path, run ID, or group."""
    candidate = Path(ref)
    if candidate.is_file() and candidate.suffix.lower() == ".csv":
        rows = _read_csv_rows(candidate)
        return {
            "label": candidate.stem,
            "kind": "csv",
            "n_runs": 1,
            "splits": [],
            "metrics_summary": {},
            "score_rows": rows,
        }

    if candidate.is_dir():
        rows: list[dict[str, Any]] = []
        if score_artifact and (candidate / score_artifact).is_file():
            rows = _read_csv_rows(candidate / score_artifact)
        else:
            csv_files = sorted(candidate.glob("*.csv"))
            if csv_files:
                rows = _read_csv_rows(csv_files[0])

        scalar_metrics: dict[str, float | int | None] = {}
        splits: list[str] = []
        for meta_name in ("summary.json", "metrics.json"):
            meta_file = candidate / meta_name
            if meta_file.is_file():
                payload = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(payload.get("split"), str):
                    splits.append(payload["split"])
                for key, val in payload.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        scalar_metrics[key] = val
        return {
            "label": candidate.name,
            "kind": "directory",
            "n_runs": 1,
            "splits": sorted(set(splits)),
            "metrics_summary": aggregate_seed_metrics([scalar_metrics]) if scalar_metrics else {},
            "score_rows": rows,
        }

    # Resolves via MLflow (run ID, group tag, or run name).
    from mlflow.tracking import MlflowClient

    target = resolve_tracking_uri(
        env_uri=tracking_uri,
        local_root=local_root,
        env_file=env_file,
    )
    client = MlflowClient(tracking_uri=target.uri)

    matched_runs: list[Any] = []
    kind = "run"
    try:
        matched_runs = [client.get_run(ref)]
    except Exception:
        all_exps = [e.experiment_id for e in client.search_experiments()]
        if all_exps:
            group_tag = f"{tag_prefix}.group"
            role_tag = f"{tag_prefix}.group_role"
            all_runs: list[Any] = []
            for exp_id in all_exps:
                token: str | None = None
                while True:
                    page = client.search_runs(
                        experiment_ids=[exp_id], max_results=1000, page_token=token
                    )
                    all_runs.extend(page)
                    token = getattr(page, "token", None)
                    if not token:
                        break
            group_runs = [
                r
                for r in all_runs
                if r.data.tags.get(group_tag) == ref and r.data.tags.get(role_tag) != "parent"
            ]
            if group_runs:
                matched_runs = group_runs
                kind = "group"
            else:
                name_runs = [
                    r
                    for r in all_runs
                    if r.data.tags.get("mlflow.runName") == ref
                    or getattr(r.info, "run_name", None) == ref
                ]
                if name_runs:
                    matched_runs = [name_runs[0]]

    if not matched_runs:
        raise FileNotFoundError(
            f"Reference {ref!r} not found as file, directory, MLflow run ID, run name, or group tag."
        )

    splits_found: set[str] = set()
    metric_dicts: list[dict[str, float | int | None]] = []
    tables: list[list[dict[str, Any]]] = []

    for run in matched_runs:
        tags = run.data.tags
        for split_key in (f"{tag_prefix}.split", "split", "eval.split"):
            if split_key in tags:
                splits_found.add(tags[split_key])
        metric_dicts.append(dict(run.data.metrics))

        if score_artifact:
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    local_csv = Path(
                        client.download_artifacts(run.info.run_id, score_artifact, dst_path=tmp)
                    )
                    if local_csv.is_file():
                        tables.append(_read_csv_rows(local_csv))
            except Exception:
                pass

    inferred_metrics = list(metric_cols or [])
    if not inferred_metrics and tables and tables[0]:
        inferred_metrics = [
            col for col in tables[0][0] if col not in set(id_cols) and col != group_col
        ]

    avg_rows = (
        _average_sample_tables(tables, id_cols, inferred_metrics, group_col=group_col)
        if tables
        else []
    )

    return {
        "label": ref,
        "kind": kind,
        "n_runs": len(matched_runs),
        "splits": sorted(splits_found),
        "metrics_summary": aggregate_seed_metrics(metric_dicts),
        "score_rows": avg_rows,
    }


def _is_test_metric_key(name: str) -> bool:
    low = str(name).strip().lower()
    return low == "test" or low.startswith(("test/", "test_"))


def compare_runs_or_groups(
    ref_a: str,
    ref_b: str,
    *,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    env_file: Path | str | None = None,
    score_artifact: str | None = None,
    id_cols: Sequence[str] = ("sample_id",),
    metric_cols: Sequence[str] | None = None,
    group_col: str | None = None,
    tag_prefix: str = "exp",
    split_policy: str = "warn",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compares two runs, directories, CSV files, or seed groups with paired tests."""
    loaded_a = _load_reference(
        ref_a,
        tracking_uri=tracking_uri,
        local_root=local_root,
        env_file=env_file,
        score_artifact=score_artifact,
        id_cols=id_cols,
        metric_cols=metric_cols,
        group_col=group_col,
        tag_prefix=tag_prefix,
    )
    loaded_b = _load_reference(
        ref_b,
        tracking_uri=tracking_uri,
        local_root=local_root,
        env_file=env_file,
        score_artifact=score_artifact,
        id_cols=id_cols,
        metric_cols=metric_cols,
        group_col=group_col,
        tag_prefix=tag_prefix,
    )

    split_warnings: list[str] = []
    splits_a = set(loaded_a["splits"])
    splits_b = set(loaded_b["splits"])
    if splits_a and splits_b and splits_a != splits_b:
        split_warnings.append(
            f"Split mismatch between {loaded_a['label']} ({sorted(splits_a)}) and {loaded_b['label']} ({sorted(splits_b)})."
        )
    if "testing" in (splits_a | splits_b) or "test" in (splits_a | splits_b):
        msg = "Comparison includes the test split. Use validation split for model selection; reserve test split for final reporting."
        if split_policy == "strict":
            raise ValueError(msg)
        split_warnings.append(msg)

    resolved_metric_cols = list(metric_cols or [])
    if not resolved_metric_cols and loaded_a["score_rows"] and loaded_b["score_rows"]:
        shared_cols = [
            c
            for c in loaded_a["score_rows"][0]
            if c in loaded_b["score_rows"][0] and c not in set(id_cols) and c != group_col
        ]
        resolved_metric_cols = [
            c
            for c in shared_cols
            if any(_to_float_or_none(r.get(c)) is not None for r in loaded_a["score_rows"])
        ]

    excluded_test_metrics: list[str] = []
    if split_policy == "strict":
        filtered_paired: list[str] = []
        for col in resolved_metric_cols:
            if _is_test_metric_key(col):
                excluded_test_metrics.append(col)
            else:
                filtered_paired.append(col)
        resolved_metric_cols = filtered_paired

    paired_rows: list[dict[str, Any]] = []
    if loaded_a["score_rows"] and loaded_b["score_rows"] and resolved_metric_cols:
        paired_rows = compare_score_tables(
            loaded_a["score_rows"],
            loaded_b["score_rows"],
            id_cols=id_cols,
            metric_cols=resolved_metric_cols,
            group_col=group_col,
            label_a=loaded_a["label"],
            label_b=loaded_b["label"],
            n_boot=n_boot,
            seed=seed,
        )

    scalar_keys = sorted(set(loaded_a["metrics_summary"]) | set(loaded_b["metrics_summary"]))
    scalar_comparison: list[dict[str, Any]] = []
    for key in scalar_keys:
        if split_policy == "strict" and _is_test_metric_key(key):
            if key not in excluded_test_metrics:
                excluded_test_metrics.append(key)
            continue
        sa = loaded_a["metrics_summary"].get(key, {})
        sb = loaded_b["metrics_summary"].get(key, {})
        ma, mb = sa.get("mean"), sb.get("mean")
        scalar_comparison.append(
            {
                "metric": key,
                "a_formatted": sa.get("formatted"),
                "b_formatted": sb.get("formatted"),
                "mean_a": ma,
                "sd_a": sa.get("sd"),
                "mean_b": mb,
                "sd_b": sb.get("sd"),
                "diff": (mb - ma) if (ma is not None and mb is not None) else None,
            }
        )

    if excluded_test_metrics:
        split_warnings.append(
            "Strict split policy excluded test metrics from comparison: "
            + ", ".join(sorted(excluded_test_metrics))
        )

    return {
        "ref_a": {
            "ref": ref_a,
            "label": loaded_a["label"],
            "kind": loaded_a["kind"],
            "n_runs": loaded_a["n_runs"],
            "splits": loaded_a["splits"],
        },
        "ref_b": {
            "ref": ref_b,
            "label": loaded_b["label"],
            "kind": loaded_b["kind"],
            "n_runs": loaded_b["n_runs"],
            "splits": loaded_b["splits"],
        },
        "split_warnings": split_warnings,
        "excluded_test_metrics": sorted(excluded_test_metrics),
        "paired_tests": paired_rows,
        "scalar_comparison": scalar_comparison,
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def format_comparison_markdown(result: dict[str, Any]) -> str:
    """Formats a compare_runs_or_groups result as a Markdown report."""
    la = result["ref_a"]["label"]
    lb = result["ref_b"]["label"]
    lines: list[str] = [f"# Comparison: {la} vs {lb}", ""]

    for warn in result.get("split_warnings", []):
        lines.append(f"> Warning: {warn}")
    if result.get("split_warnings"):
        lines.append("")

    paired = result.get("paired_tests", [])
    if paired:
        lines.append("## Paired Wilcoxon Tests and Bootstrap 95% CI (B - A)")
        lines.append("")
        lines.append(
            f"| Stratum | Metric | n | {la} (mean ± SD) | {lb} (mean ± SD) | Diff (B-A) | 95% CI | Wilcoxon p |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in paired:
            a_txt = (
                f"{_fmt(row['mean_a'])} ± {_fmt(row['sd_a'])}"
                if row["sd_a"] is not None
                else _fmt(row["mean_a"])
            )
            b_txt = (
                f"{_fmt(row['mean_b'])} ± {_fmt(row['sd_b'])}"
                if row["sd_b"] is not None
                else _fmt(row["mean_b"])
            )
            ci_txt = (
                f"[{_fmt(row['ci95_low'])}, {_fmt(row['ci95_high'])}]"
                if row["ci95_low"] is not None and row["ci95_high"] is not None
                else ""
            )
            lines.append(
                f"| {row['stratum']} | {row['metric']} | {row['n_paired']} | "
                f"{a_txt} | {b_txt} | {_fmt(row['mean_diff'])} | {ci_txt} | {_fmt(row['p_value'])} |"
            )
        lines.append("")

    scalars = result.get("scalar_comparison", [])
    if scalars:
        lines.append("## Scalar Run Metrics")
        lines.append("")
        lines.append(f"| Metric | {la} | {lb} | Diff (B-A) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for row in scalars:
            lines.append(
                f"| {row['metric']} | {row.get('a_formatted') or ''} | "
                f"{row.get('b_formatted') or ''} | {_fmt(row.get('diff'))} |"
            )
        lines.append("")

    return "\n".join(lines)
