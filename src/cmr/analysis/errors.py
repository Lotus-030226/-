"""Slice-level error analysis of a segmentation model on a labeled slice split."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

CLASS_NAMES = {1: "RV", 2: "MYO", 3: "LV"}
BOUNDARY_BAND_PX = 2


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def _boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def slice_class_stats(gt: np.ndarray, pred: np.ndarray, cls: int) -> dict[str, Any] | None:
    """Returns error statistics of one class on one slice, or None if the class is absent in both masks."""
    g, p = gt == cls, pred == cls
    if not g.any() and not p.any():
        return None
    fn, fp = g & ~p, p & ~g
    err = fn | fp
    near = ndimage.binary_dilation(_boundary(g), iterations=BOUNDARY_BAND_PX) if g.any() else np.zeros_like(g)
    n_err = int(err.sum())
    gt_edge, pred_edge = int(_boundary(g).sum()), int(_boundary(p).sum())
    stats: dict[str, Any] = {
        "class": CLASS_NAMES[cls],
        "dice": _dice(g, p),
        "gt_px": int(g.sum()),
        "pred_px": int(p.sum()),
        "fn_px": int(fn.sum()),
        "fp_px": int(fp.sum()),
        "boundary_error_frac": float((err & near).sum() / n_err) if n_err else 0.0,
        "pred_components": int(ndimage.label(p)[1]),
        "edge_ratio": float(pred_edge / gt_edge) if gt_edge else float("nan"),
    }
    # Where the missed pixels went (most common wrong label).
    if fn.any():
        wrong = pred[fn]
        stats["fn_mostly_as"] = CLASS_NAMES.get(int(np.bincount(wrong, minlength=4)[1:].argmax()) + 1, "BG") \
            if (wrong > 0).any() else "BG"
    else:
        stats["fn_mostly_as"] = ""
    stats["error_type"] = classify_error(stats)
    return stats


def classify_error(s: dict[str, Any]) -> str:
    """Names the dominant error type of one class on one slice."""
    if s["gt_px"] == 0:
        return "spurious (class absent in GT)"
    if s["pred_px"] == 0:
        return "missed (class absent in prediction)"
    if s["pred_components"] > 1 and s["fp_px"] >= s["fn_px"]:
        return "fragments (extra components)"
    if s["boundary_error_frac"] >= 0.7:
        return "boundary (over 70% of errors within 2 px of GT edge)"
    if s["fn_px"] > 1.5 * s["fp_px"]:
        return "FN-dominant (under-segmentation)"
    if s["fp_px"] > 1.5 * s["fn_px"]:
        return "FP-dominant (over-segmentation)"
    return "mixed"


def analyze_slices(images: np.ndarray, gts: np.ndarray, preds: np.ndarray, meta: list[dict[str, Any]]) -> pd.DataFrame:
    """Returns one row per slice and class with Dice and error statistics."""
    rows: list[dict[str, Any]] = []
    for i, (gt, pred) in enumerate(zip(gts, preds)):
        for cls in CLASS_NAMES:
            stats = slice_class_stats(gt, pred, cls)
            if stats is None:
                continue
            m = meta[i]
            n = max(int(m.get("n_slices", 1)), 1)
            pos = float(m.get("slice", 0)) / max(n - 1, 1)
            rows.append({"index": i, "patient": m.get("patient"), "frame": m.get("frame"), "slice": m.get("slice"),
                         "n_slices": n, "position": "base" if pos < 1 / 3 else "apex" if pos > 2 / 3 else "mid", **stats})
    return pd.DataFrame(rows)


def slice_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to one row per slice: mean Dice over classes present in GT, and the worst class."""
    gt_present = df[df["gt_px"] > 0]
    agg = gt_present.groupby("index").agg(dice=("dice", "mean"), patient=("patient", "first"), frame=("frame", "first"),
                                           slice=("slice", "first"), position=("position", "first"))
    worst = gt_present.sort_values("dice").groupby("index").first()[["class", "dice", "error_type", "fn_px", "fp_px"]]
    worst.columns = ["worst_class", "worst_dice", "error_type", "fn_px", "fp_px"]
    return agg.join(worst).sort_values("dice").reset_index()


def summarize(df: pd.DataFrame, scores: pd.DataFrame, top: int) -> dict[str, Any]:
    """Builds the aggregate tables used in the report."""
    gt = df[df["gt_px"] > 0]
    worst = scores.head(top)
    return {
        "n_slices": int(scores.shape[0]),
        "mean_slice_dice": float(scores["dice"].mean()),
        "median_slice_dice": float(scores["dice"].median()),
        "worst_n": top,
        "worst_n_mean_dice": float(worst["dice"].mean()),
        "worst_n_error_types": worst["error_type"].value_counts().to_dict(),
        "worst_n_by_position": worst["position"].value_counts().to_dict(),
        "worst_n_by_class": worst["worst_class"].value_counts().to_dict(),
        "dice_by_class": gt.groupby("class")["dice"].mean().round(4).to_dict(),
        "dice_by_position": gt.groupby("position")["dice"].mean().round(4).to_dict(),
        "dice_by_class_position": {f"{k[0]}/{k[1]}": round(float(v), 4) for k, v in gt.groupby(["class", "position"])["dice"].mean().items()},
        "total_fn_px_by_class": gt.groupby("class")["fn_px"].sum().to_dict(),
        "total_fp_px_by_class": gt.groupby("class")["fp_px"].sum().to_dict(),
        "all_slices_error_types": gt.sort_values("dice").groupby("index").first()["error_type"].value_counts().to_dict(),
        "mean_edge_ratio_by_class": gt.groupby("class")["edge_ratio"].mean().round(3).to_dict(),
    }


def plot_worst(images: np.ndarray, gts: np.ndarray, preds: np.ndarray, scores: pd.DataFrame, out_dir: Path, per_page: int = 5) -> list[Path]:
    """Saves pages of GT / prediction / error-map triplets for the worst slices."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["black", "#3b82f6", "#f59e0b", "#ef4444"])
    paths: list[Path] = []
    for page, start in enumerate(range(0, len(scores), per_page), 1):
        chunk = scores.iloc[start:start + per_page]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(10.5, 3.4 * len(chunk)), squeeze=False)
        for r, (_, row) in enumerate(chunk.iterrows()):
            i = int(row["index"])
            img, gt, pred = images[i], gts[i], preds[i]
            if img.ndim == 3:
                img = img[img.shape[0] // 2]
            ys, xs = np.nonzero((gt > 0) | (pred > 0))
            cy, cx = int(ys.mean()), int(xs.mean())
            h = 64
            sl = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h))
            err = np.zeros(gt.shape + (4,))
            fn_m, fp_m = (gt > 0) & (pred != gt) & (pred == 0), (pred > 0) & (gt == 0)
            wrong = (gt > 0) & (pred > 0) & (pred != gt)
            err[fn_m] = (1, 0, 0, 0.85)
            err[fp_m] = (0, 0.4, 1, 0.85)
            err[wrong] = (1, 0.8, 0, 0.85)
            titles = [f"GT  {row['patient']} s{row['slice']}", f"Pred  Dice {row['dice']:.3f}", f"{row['worst_class']}: {row['error_type'].split(' (')[0]}"]
            for c, title in enumerate(titles):
                ax = axes[r][c]
                ax.imshow(img[sl], cmap="gray")
                if c == 0:
                    ax.imshow(np.ma.masked_equal(gt, 0)[sl], cmap=cmap, vmin=0, vmax=3, alpha=0.5, interpolation="nearest")
                elif c == 1:
                    ax.imshow(np.ma.masked_equal(pred, 0)[sl], cmap=cmap, vmin=0, vmax=3, alpha=0.5, interpolation="nearest")
                else:
                    ax.imshow(err[sl], interpolation="nearest")
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        fig.suptitle("Colors: RV blue, MYO orange, LV red. Error map: red = missed (FN), blue = extra (FP), yellow = wrong class", fontsize=9)
        fig.tight_layout()
        path = out_dir / f"worst_page{page}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def run_error_analysis(checkpoint: Path, split_dir: Path, out_dir: Path, *, top: int = 20, device: str | None = None, batch_size: int = 32) -> dict[str, Any]:
    """Predicts a labeled slice split with float32, writes tables, a summary and worst-slice figures."""
    import torch

    from cmr.seg.model import load_checkpoint
    from cmr.seg.train import ACDCDataset
    from cmr.utils.device import get_device_config

    cfg = get_device_config(device)
    model, bundle = load_checkpoint(checkpoint, device=cfg.device)
    ckpt_cfg = bundle.get("config") if isinstance(bundle, dict) else {}
    slice_context = (
        int(ckpt_cfg.get("slice_context", ckpt_cfg.get("in_channels", 1)))
        if isinstance(ckpt_cfg, dict)
        else 1
    )
    ds = ACDCDataset(split_dir, slice_context=slice_context)
    meta = []
    for name in ds.filenames:
        d = torch.load(Path(split_dir) / name, map_location="cpu", weights_only=True)
        meta.append(d.get("meta", {}))
    preds = []
    with torch.inference_mode():
        for s in range(0, len(ds), batch_size):
            logits = model(ds.images[s:s + batch_size].to(cfg.device))
            preds.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
    center_ch = ds.images.shape[1] // 2
    preds_np, gts_np, imgs_np = (
        np.concatenate(preds),
        ds.labels.numpy().astype(np.uint8),
        ds.images[:, center_ch].numpy(),
    )
    df = analyze_slices(imgs_np, gts_np, preds_np, meta)
    scores = slice_scores(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "slice_class_errors.csv", index=False)
    scores.to_csv(out_dir / "slice_scores.csv", index=False)
    summary = summarize(df, scores, top)
    summary["checkpoint"] = str(checkpoint)
    summary["split_dir"] = str(split_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    plot_worst(imgs_np, gts_np, preds_np, scores.head(top), out_dir)
    return summary
