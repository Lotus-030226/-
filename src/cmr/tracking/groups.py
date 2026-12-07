"""Groups multi-seed experiments and aggregates metrics as mean and SD."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .logger import SafeTracker


def aggregate_seed_metrics(
    metric_dicts: Sequence[dict[str, float | int | None]],
) -> dict[str, dict[str, Any]]:
    """Aggregates scalar metric dicts across repeated seeds into mean, SD, median, min, max.

    The function ignores missing, None, or non-finite values. It never zero-fills them.
    """
    keys: list[str] = []
    seen: set[str] = set()
    for md in metric_dicts:
        for key in md:
            if key not in seen:
                seen.add(key)
                keys.append(key)

    summary: dict[str, dict[str, Any]] = {}
    for key in keys:
        vals: list[float] = []
        for md in metric_dicts:
            raw = md.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            fval = float(raw)
            if math.isfinite(fval):
                vals.append(fval)

        if not vals:
            summary[key] = {
                "n": 0,
                "mean": None,
                "sd": None,
                "median": None,
                "min": None,
                "max": None,
                "formatted": None,
            }
            continue

        arr = np.asarray(vals, dtype=float)
        mean_val = float(np.mean(arr))
        sd_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else None
        formatted = f"{mean_val:.4f} ± {sd_val:.4f}" if sd_val is not None else f"{mean_val:.4f}"
        summary[key] = {
            "n": len(vals),
            "mean": mean_val,
            "sd": sd_val,
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "formatted": formatted,
        }
    return summary


def run_seed_group(
    seeds: Sequence[int],
    run_fn: Callable[[int, str, str | None], dict[str, Any]],
    *,
    group_name: str,
    experiment_name: str = "default",
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    env_file: Path | str | None = None,
    tag_prefix: str = "exp",
    extra_tags: dict[str, str] | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Runs a callback across multiple seeds under one shared group tag and parent run.

    run_fn(seed, group_name, parent_run_id) must return a dict. The dict holds a 'metrics'
    mapping of {metric_name: scalar_value}, or is itself a flat metric dict.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed")

    parent_tags: dict[str, Any] = {
        f"{tag_prefix}.group": group_name,
        f"{tag_prefix}.group_role": "parent",
        f"{tag_prefix}.seeds": ",".join(str(s) for s in seed_list),
        f"{tag_prefix}.n_seeds": str(len(seed_list)),
        **(extra_tags or {}),
    }

    per_seed_results: list[dict[str, Any]] = []
    per_seed_metrics: list[dict[str, float | int | None]] = []

    with SafeTracker(
        experiment_name,
        run_name=f"{group_name}-group",
        tracking_uri=tracking_uri,
        local_root=local_root,
        env_file=env_file,
        tags=parent_tags,
        tag_prefix=tag_prefix,
        enabled=enabled,
    ) as parent_tracker:
        parent_tracker.log_params(
            {
                "group_name": group_name,
                "seeds": seed_list,
                "n_seeds": len(seed_list),
            }
        )

        for seed in seed_list:
            res = run_fn(seed, group_name, parent_tracker.run_id)
            per_seed_results.append({"seed": seed, "result": res})
            if isinstance(res, dict) and isinstance(res.get("metrics"), dict):
                per_seed_metrics.append(res["metrics"])
            elif isinstance(res, dict):
                scalar_only = {
                    k: v
                    for k, v in res.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                per_seed_metrics.append(scalar_only)
            else:
                per_seed_metrics.append({})

        summary = aggregate_seed_metrics(per_seed_metrics)

        flat_summary_metrics: dict[str, float | None] = {}
        for key, stats in summary.items():
            if stats["mean"] is not None:
                flat_summary_metrics[f"group/mean/{key}"] = stats["mean"]
            if stats["sd"] is not None:
                flat_summary_metrics[f"group/sd/{key}"] = stats["sd"]
        parent_tracker.log_metrics(flat_summary_metrics)

        payload = {
            "group_name": group_name,
            "parent_run_id": parent_tracker.run_id,
            "seeds": seed_list,
            "summary": summary,
            "runs": per_seed_results,
        }
        parent_tracker.log_dict(payload, "group_summary.json")

    return payload
