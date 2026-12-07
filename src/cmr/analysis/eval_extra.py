"""Slice-level evaluation of a checkpoint on one extra source, filtered by vendor."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from cmr.data.extra_sources import ExtraSourceSpec, load_extra_source
from cmr.seg.metrics import confusion_matrix
from cmr.seg.model import load_checkpoint
from cmr.utils.device import autocast, get_device_config

CLASS_NAMES = ("RV", "MYO", "LV")


def dice_from_confusion(cm: np.ndarray) -> dict[str, float | None]:
    """Global Dice per foreground class and their mean from a confusion matrix (rows target, columns prediction)."""
    out: dict[str, float | None] = {}
    for idx, name in enumerate(CLASS_NAMES, start=1):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        denom = 2 * tp + fp + fn
        out[name] = None if denom <= 0 else 2 * tp / denom
    present = [v for v in out.values() if v is not None]
    out["mean"] = float(np.mean(present)) if present else None
    return out


def load_excluded_cases(path: Path | str) -> list[str]:
    """Reads case ids from an extra_cases.json file or a run directory that contains it."""
    p = Path(path)
    if p.is_dir():
        p = p / "extra_cases.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read exclusion file {p}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list) or not data["sources"]:
        raise ValueError(f"Exclusion file {p} must be an object with a non-empty 'sources' list")
    ids: set[str] = set()
    for i, source in enumerate(data["sources"]):
        if not isinstance(source, dict) or not isinstance(source.get("case_ids"), list):
            raise ValueError(f"Exclusion file {p}: sources[{i}] needs a 'case_ids' list")
        ids.update(str(c) for c in source["case_ids"])
    if not ids:
        raise ValueError(f"Exclusion file {p} lists no case ids")
    return sorted(ids)


def evaluate_extra_source(
    checkpoint: Path | str,
    extra_dir: Path | str,
    *,
    vendors: Sequence[str] | None,
    out_dir: Path | str,
    device: str | None = None,
    batch_size: int = 32,
    exclude_cases_from: Path | str | None = None,
) -> dict[str, Any]:
    """Predicts the slices of one vendor subset and writes global, per-class and per-case Dice."""
    cfg = get_device_config(device)
    model, bundle = load_checkpoint(checkpoint, device=cfg.device)
    slice_context = int((bundle.get("config") or {}).get("slice_context", 1))
    excluded = load_excluded_cases(exclude_cases_from) if exclude_cases_from is not None else []
    include = tuple(vendors) if vendors else None
    candidates = load_extra_source(
        ExtraSourceSpec(path=Path(extra_dir), include_vendors=include), seed=0, slice_context=slice_context
    ).selected_cases if excluded else []
    n_before = len(candidates) if excluded else None
    spec = ExtraSourceSpec(path=Path(extra_dir), include_vendors=include, exclude_cases=tuple(excluded))
    if n_before is not None and not set(excluded) & set(candidates):
        raise ValueError(
            f"None of the {len(excluded)} excluded cases from {exclude_cases_from} is in the evaluated set; wrong file?"
        )
    data = load_extra_source(spec, seed=0, slice_context=slice_context)
    if data.n_slices == 0:
        raise ValueError(f"No slices selected in {extra_dir} for vendors {vendors}")
    model.eval()
    total = np.zeros((4, 4), dtype=np.int64)
    per_case: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for start in range(0, data.n_slices, batch_size):
            images = data.images[start:start + batch_size].to(cfg.device)
            labels = data.labels[start:start + batch_size].to(cfg.device)
            with autocast(cfg):
                logits = model(images)
            preds = logits.argmax(dim=1)
            for j in range(images.size(0)):
                case = data.filenames[start + j].split("_frame", 1)[0]
                cm = confusion_matrix(preds[j:j + 1], labels[j:j + 1])
                total += cm
                per_case[case] = per_case.get(case, np.zeros((4, 4), dtype=np.int64)) + cm
    summary = {
        "checkpoint": str(checkpoint),
        "extra_dir": str(extra_dir),
        "vendors": list(vendors) if vendors else None,
        "n_slices": data.n_slices,
        "n_cases": len(per_case),
        "slice_context": slice_context,
        "n_excluded_cases": (n_before - len(data.selected_cases)) if n_before is not None else 0,
        "n_evaluated_cases": len(data.selected_cases),
        "global_dice": dice_from_confusion(total),
        "case_dice_mean": None,
    }
    rows = []
    for case, cm in sorted(per_case.items()):
        d = dice_from_confusion(cm)
        rows.append({"case": case, **{k: d[k] for k in ("RV", "MYO", "LV", "mean")}})
    vals = [r["mean"] for r in rows if r["mean"] is not None]
    summary["case_dice_mean"] = float(np.mean(vals)) if vals else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_case.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["case", "RV", "MYO", "LV", "mean"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
