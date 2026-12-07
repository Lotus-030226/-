"""Evaluates inference post-processing on the ACDC validation split (no training)."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy import stats
import torch

from cmr.data.acdc import get_phase_paths, load_nifti_volume, read_patient_metadata
from cmr.data.preprocess import read_groups, split_patients
from cmr.seg.infer import UNetPredictor, prepare_volume, restore_labels
from cmr.seg.metrics import FOREGROUND, finalize_global_dice, init_global_counts, update_global_counts
from cmr.seg.postproc import largest_component_3d, shift_tta_average, smooth_probs_through_plane, tta_average
from cmr.utils.device import get_device_config

H, V = (-1,), (-2,)
HV = (-2, -1)
FLIPS = {
    "plain": ((),),
    "hflip": ((), H),
    "vflip": ((), V),
    "hv": ((), H, V, HV),
}
# Shift sets on the 256x256 model grid: identity plus four axis shifts.
SHIFTS = {
    "shift4": ((0, 0), (4, 0), (-4, 0), (0, 4), (0, -4)),
    "shift8": ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)),
}
# Flip configs are a negative control: the model never saw flipped hearts.
NEGATIVE_CONTROL = {"tta_hflip", "tta_vflip", "tta_hv", "tta_hv+lcc3d", "tta_hv+smooth_w0.1+lcc3d"}
# name -> (flip set, smoothing weight or None, apply lcc3d)
CONFIGS = {
    "plain": ("plain", None, False),
    "tta_hflip": ("hflip", None, False),
    "tta_vflip": ("vflip", None, False),
    "tta_hv": ("hv", None, False),
    "lcc3d": ("plain", None, True),
    "smooth_w0.1": ("plain", 0.1, False),
    "smooth_w0.2": ("plain", 0.2, False),
    "tta_hv+lcc3d": ("hv", None, True),
    "tta_hv+smooth_w0.1+lcc3d": ("hv", 0.1, True),
    "tta_shift4": ("shift4", None, False),
    "tta_shift8": ("shift8", None, False),
    "tta_shift4+lcc3d": ("shift4", None, True),
    "tta_shift4+smooth_w0.2+lcc3d": ("shift4", 0.2, True),
}


def volume_dice(gt: np.ndarray, pred: np.ndarray) -> list[float]:
    """Returns Dice for RV, MYO, LV. NaN when both masks are empty."""
    out = []
    for c in FOREGROUND:
        g, p = gt == c, pred == c
        denom = int(g.sum()) + int(p.sum())
        out.append(float(2 * np.count_nonzero(g & p) / denom) if denom else float("nan"))
    return out


def run_config(probs_by_flip, transform, name):
    flip_key, weight, lcc = CONFIGS[name]
    probs = probs_by_flip[flip_key]  # (N, C, H, W)
    vol = np.moveaxis(probs, 0, -1)  # (C, H, W, K)
    if weight is not None:
        vol = smooth_probs_through_plane(vol, weight)
    model_labels = np.moveaxis(vol.argmax(axis=0), -1, 0).astype(np.uint8)
    labels = restore_labels(model_labels, transform)
    return largest_component_3d(labels) if lcc else labels


def paired_stats(delta: np.ndarray) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(delta), size=(10000, len(delta)))
    means = delta[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if np.allclose(delta, 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(delta).pvalue)
    return float(delta.mean()), float(lo), float(hi), p


def fmt(x) -> str:
    return "" if x is None else f"{x:.4f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--acdc-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-patients", type=int, default=None)
    args = ap.parse_args(argv)

    train_dir = args.acdc_dir / "training"
    _, val_pids = split_patients(read_groups(train_dir), val_fraction=0.2, seed=42)
    if args.limit_patients:
        val_pids = val_pids[: args.limit_patients]
    predictor = UNetPredictor(args.checkpoint, device_cfg=get_device_config(args.device), batch_size=8)

    counts = {n: init_global_counts() for n in CONFIGS}
    per_vol: dict[str, list[list[float]]] = {n: [] for n in CONFIGS}
    for pid in val_pids:
        pdir = train_dir / pid
        paths = get_phase_paths(pdir, read_patient_metadata(pdir))
        for phase in ("ed", "es"):
            image = load_nifti_volume(paths[f"{phase}_image"])
            gt = load_nifti_volume(paths[f"{phase}_mask"], is_mask=True).data
            inputs, transform = prepare_volume(image.data, image.spacing_mm, predictor.slice_context)
            x = inputs.numpy()
            cache: dict[str, np.ndarray] = {}

            def predict_fn(arr: np.ndarray) -> np.ndarray:
                key = hashlib.md5(arr.tobytes()).hexdigest()
                if key not in cache:
                    cache[key] = predictor.predict_probs_prepared(torch.from_numpy(arr), transform)
                return cache[key]

            probs_by_flip = {k: tta_average(predict_fn, x, f) for k, f in FLIPS.items()}
            probs_by_flip.update({k: shift_tta_average(predict_fn, x, sh) for k, sh in SHIFTS.items()})
            for name in CONFIGS:
                pred = run_config(probs_by_flip, transform, name)
                update_global_counts(counts[name], gt, pred)
                per_vol[name].append(volume_dice(gt, pred))
        print(f"done {pid}", file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plain_pv = np.nanmean(np.array(per_vol["plain"]), axis=1)
    plain_global = finalize_global_dice(counts["plain"])["mean"]
    rows, paired = [], []
    for name in CONFIGS:
        g = finalize_global_dice(counts[name])
        pv = np.nanmean(np.array(per_vol[name]), axis=1)
        rows.append({
            "config": name,
            "global_dice_mean": g["mean"],
            "per_volume_dice_mean": float(np.nanmean(pv)),
            "RV": g["RV"], "MYO": g["MYO"], "LV": g["LV"],
            "delta_vs_plain": g["mean"] - plain_global,
        })
        if name != "plain":
            d, lo, hi, p = paired_stats(pv - plain_pv)
            paired.append({"config": name, "delta_per_volume_mean": d, "ci95_low": lo, "ci95_high": hi, "wilcoxon_p": p})

    with (args.out_dir / "postproc_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (args.out_dir / "postproc_paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)

    lines = [
        f"Validation volumes: {len(plain_pv)} ({len(val_pids)} patients, ED+ES)",
        "",
        "| config | global_dice_mean | per_volume_dice_mean | RV | MYO | LV | delta_vs_plain |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        label = r["config"] + (" (negative control)" if r["config"] in NEGATIVE_CONTROL else "")
        lines.append("| " + " | ".join([label] + [fmt(r[k]) for k in
                     ("global_dice_mean", "per_volume_dice_mean", "RV", "MYO", "LV", "delta_vs_plain")]) + " |")
    lines += ["", "Paired per-volume Dice delta vs plain (bootstrap 95% CI, seed 0, 10000 resamples; Wilcoxon):", "",
              "| config | mean_delta | ci95_low | ci95_high | wilcoxon_p |", "|---|---|---|---|---|"]
    for r in paired:
        label = r["config"] + (" (negative control)" if r["config"] in NEGATIVE_CONTROL else "")
        lines.append(f"| {label} | {r['delta_per_volume_mean']:+.5f} | {r['ci95_low']:+.5f} | {r['ci95_high']:+.5f} | {r['wilcoxon_p']:.4g} |")
    table = "\n".join(lines)
    (args.out_dir / "postproc_results.md").write_text(table + "\n")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
