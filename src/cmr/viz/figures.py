"""Static matplotlib figures: AHA17 bullseye, mask overlays, training curves, confusion, agreement."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Circle, Wedge  # noqa: E402
import numpy as np  # noqa: E402

TRAIN_COLOR = "#4F6D8F"
VAL_COLOR = "#B5694F"
INK = "#333333"
GRID = "#E4E4E4"

CURVE_RC = {
    "font.size": 11,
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

MASK_CMAP = ListedColormap(["black", "#3b82f6", "#f59e0b", "#ef4444"])


def plot_bullseye(
    rows: list[dict[str, Any]],
    value_key: str,
    out_path: Path | str,
    title: str,
    *,
    unit: str = "",
) -> Path:
    """Renders an AHA 17-segment bullseye plot with segment 17 explicitly unavailable."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    values = {int(r["segment_id"]): r.get(value_key) for r in rows}
    finite = [float(v) for s, v in values.items() if s != 17 and v is not None and np.isfinite(v)]
    vmin = min(finite) if finite else 0.0
    vmax = max(finite) if finite else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    def _color(seg_id: int) -> tuple[float, float, float, float]:
        val = values.get(seg_id)
        if seg_id == 17 or val is None or not np.isfinite(val):
            return (0.85, 0.85, 0.85, 1.0)
        return cmap(norm(float(val)))

    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.set_aspect("equal")
    ax.axis("off")

    # Standard AHA bullseye orientation: anterior segments centered at 12 o'clock.
    rings = [
        ([1, 2, 3, 4, 5, 6], 2.0, 3.0, 120.0),
        ([7, 8, 9, 10, 11, 12], 1.0, 2.0, 120.0),
        ([13, 14, 15, 16], 0.35, 1.0, 135.0),
    ]
    for seg_ids, r_in, r_out, start_deg in rings:
        n = len(seg_ids)
        for i, seg_id in enumerate(seg_ids):
            theta1 = start_deg - (i + 1) * 360.0 / n
            theta2 = start_deg - i * 360.0 / n
            ax.add_patch(
                Wedge(
                    (0, 0),
                    r_out,
                    theta1,
                    theta2,
                    width=r_out - r_in,
                    facecolor=_color(seg_id),
                    edgecolor="black",
                    linewidth=1.0,
                )
            )
            mid_rad = np.deg2rad((theta1 + theta2) / 2.0)
            mid_r = (r_in + r_out) / 2.0
            val = values.get(seg_id)
            label = f"{seg_id}\n{float(val):.1f}" if (val is not None and np.isfinite(val)) else str(seg_id)
            ax.text(
                mid_r * np.cos(mid_rad),
                mid_r * np.sin(mid_rad),
                label,
                ha="center",
                va="center",
                fontsize=9,
                color="black",
            )

    ax.add_patch(Circle((0, 0), 0.35, facecolor=(0.85, 0.85, 0.85, 1.0), edgecolor="black"))
    ax.text(0, 0, "17\nN/A", ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_title(title)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.72, label=unit or value_key)
    fig.tight_layout()
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return dest


def _pick_slice(mask: np.ndarray) -> int:
    lv_counts = np.sum(mask == 3, axis=(0, 1))
    if np.any(lv_counts > 0):
        return int(np.argmax(lv_counts))
    fg_counts = np.sum(mask > 0, axis=(0, 1))
    if np.any(fg_counts > 0):
        return int(np.argmax(fg_counts))
    return mask.shape[2] // 2


def _draw_overlay_ax(
    ax,
    image2d: np.ndarray,
    mask2d: np.ndarray,
    title: str,
    aspect: float,
) -> None:
    lo, hi = np.percentile(image2d, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    ax.imshow(image2d.T, cmap="gray", origin="lower", vmin=lo, vmax=hi, aspect=aspect)
    ax.imshow(
        np.ma.masked_equal(mask2d.T, 0),
        cmap=MASK_CMAP,
        vmin=0,
        vmax=3,
        origin="lower",
        alpha=0.5,
        aspect=aspect,
        interpolation="nearest",
    )
    ax.set(title=title, xlabel="Voxel i", ylabel="Voxel j")


def plot_mask_overlay(
    ed_image: np.ndarray,
    ed_mask: np.ndarray,
    es_image: np.ndarray,
    es_mask: np.ndarray,
    out_path: Path | str,
    *,
    title: str = "Native-grid segmentation overlay",
    gt_ed: np.ndarray | None = None,
    gt_es: np.ndarray | None = None,
    spacing: tuple[float, float, float] | None = None,
) -> Path:
    """Plots ED/ES mask overlays (1x2 single prediction or 2x2 GT vs U-Net comparison)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    aspect = float(spacing[1] / spacing[0]) if spacing is not None and spacing[0] > 0 else 1.0

    z_ed = _pick_slice(gt_ed if gt_ed is not None else ed_mask)
    z_es = _pick_slice(gt_es if gt_es is not None else es_mask)

    if gt_ed is not None and gt_es is not None:
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.4), layout="constrained")
        _draw_overlay_ax(axes[0, 0], ed_image[:, :, z_ed], gt_ed[:, :, z_ed], f"ED GT (slice {z_ed})", aspect)
        _draw_overlay_ax(axes[0, 1], ed_image[:, :, z_ed], ed_mask[:, :, z_ed], f"ED U-Net (slice {z_ed})", aspect)
        _draw_overlay_ax(axes[1, 0], es_image[:, :, z_es], gt_es[:, :, z_es], f"ES GT (slice {z_es})", aspect)
        _draw_overlay_ax(axes[1, 1], es_image[:, :, z_es], es_mask[:, :, z_es], f"ES U-Net (slice {z_es})", aspect)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), layout="constrained")
        _draw_overlay_ax(axes[0], ed_image[:, :, z_ed], ed_mask[:, :, z_ed], f"ED U-Net (slice {z_ed})", aspect)
        _draw_overlay_ax(axes[1], es_image[:, :, z_es], es_mask[:, :, z_es], f"ES U-Net (slice {z_es})", aspect)

    fig.suptitle(f"{title}\nBlue RV / amber MYO / red LV", fontsize=11)
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    return dest


def plot_training_curves(
    history: dict[str, np.ndarray],
    out_path: Path | str,
    best_epoch: int | None = None,
) -> Path:
    """Plots 2x2 training curves (loss, global Dice, mIoU, PA) to curves.png."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not history or len(history.get("epoch", [])) == 0:
        return dest

    def _pair(ax, key: str, title: str, ylabel: str, ylim: tuple[float, float] | None) -> None:
        ax.plot(history["epoch"], history[f"train_{key}"], color=TRAIN_COLOR, linewidth=1.8, label="Train")
        ax.plot(history["epoch"], history[f"val_{key}"], color=VAL_COLOR, linewidth=1.8, label="Val")
        if best_epoch is not None:
            ax.axvline(best_epoch, color="#9A9A9A", linestyle=":", linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(loc="best")

    with plt.rc_context(CURVE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
        _pair(axes[0, 0], "loss", "Loss", "Loss", None)
        _pair(axes[0, 1], "dice", "Global Dice (RV, MYO, LV)", "Dice", (0.0, 1.0))
        _pair(axes[1, 0], "miou", "mIoU (RV, MYO, LV)", "IoU", (0.0, 1.0))
        _pair(axes[1, 1], "pa", "Pixel accuracy", "PA", None)
        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        plt.close(fig)
    return dest


def plot_confusion_matrix(
    pred_cm: list[list[int]] | np.ndarray,
    classes: tuple[str, ...] | list[str],
    out_path: Path | str,
    *,
    gt_cm: list[list[int]] | np.ndarray | None = None,
    pred_title: str = "U-Net features",
    gt_title: str = "GT features",
    suptitle: str = "Research disease candidates (review required; not clinical diagnosis)",
) -> Path:
    """Plots one confusion matrix or paired GT vs U-Net confusion matrices."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    panels: list[tuple[np.ndarray, str]] = []
    if gt_cm is not None:
        panels.append((np.asarray(gt_cm), gt_title))
    panels.append((np.asarray(pred_cm), pred_title))

    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.2 * len(panels), 4.8), layout="constrained", squeeze=False
    )
    for ax, (matrix, title) in zip(axes[0], panels):
        vmax = max(int(np.max(matrix)), 1) if matrix.size else 1
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(j, i, str(int(val)), ha="center", va="center", color="black", fontsize=10)
        ax.set(
            xticks=range(len(classes)),
            yticks=range(len(classes)),
            xticklabels=classes,
            yticklabels=classes,
            xlabel="Research top candidate",
            ylabel="Dataset label (evaluation only)",
            title=title,
        )
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    return dest


def plot_clinical_agreement(
    paired_errors: dict[str, dict[str, Any]],
    out_path: Path | str,
    *,
    title: str = "Clinical agreement: U-Net minus GT (red dashed: 95% LoA)",
) -> Path:
    """Plots 2x2 Bland-Altman clinical agreement panels for LV/RV EDV and EF."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    specs = (
        ("lv_edv_ml", "LV EDV", "mL", "mL"),
        ("rv_edv_ml", "RV EDV", "mL", "mL"),
        ("lv_ef_pct", "LV EF", "%", "pp"),
        ("rv_ef_pct", "RV EF", "%", "pp"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), layout="constrained")
    for ax, (metric, label, mean_unit, err_unit) in zip(axes.flat, specs):
        detail = paired_errors.get(metric, {})
        pairs = detail.get("patient_errors", [])
        if pairs:
            avg = [(p["gt"] + p["prediction"]) / 2.0 for p in pairs]
            err = [p["signed_error"] for p in pairs]
            ax.scatter(avg, err, s=20, alpha=0.75, color=TRAIN_COLOR)
            bias = detail.get("bias")
            if bias is not None:
                ax.axhline(bias, color="black", linewidth=1.2, label=f"Bias {bias:.2f}")
            loa = detail.get("loa95")
            if loa:
                ax.axhline(loa[0], color="tab:red", linestyle="--", linewidth=1.1)
                ax.axhline(loa[1], color="tab:red", linestyle="--", linewidth=1.1)
            mae = detail.get("mae")
            mae_txt = f"{mae:.2f}" if mae is not None else "N/A"
            ax.set_title(f"{label}: n={len(pairs)}, MAE={mae_txt} {err_unit}")
            ax.legend(fontsize=8)
        else:
            ax.set_title(f"{label}: no paired samples")
        ax.set_xlabel(f"Mean of GT and U-Net ({mean_unit})")
        ax.set_ylabel(f"U-Net minus GT ({err_unit})")
        ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    return dest


def plot_group_bullseye_panel(
    group_values: dict[str, dict[int, float | None]],
    out_path: Path | str,
    *,
    title: str = "AHA 17-segment group medians",
    unit: str = "",
    significant_segments: dict[str, set[int]] | None = None,
    group_counts: dict[str, int] | None = None,
) -> Path:
    """Plots a multi-group AHA 17-segment bullseye panel with segment 17 unavailable."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    groups = list(group_values.keys())
    if not groups:
        return dest

    all_finite = [
        float(v)
        for seg_map in group_values.values()
        for seg_id, v in seg_map.items()
        if seg_id != 17 and v is not None and np.isfinite(v)
    ]
    vmin = min(all_finite) if all_finite else 0.0
    vmax = max(all_finite) if all_finite else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    rings = [
        ([1, 2, 3, 4, 5, 6], 2.0, 3.0, 120.0),
        ([7, 8, 9, 10, 11, 12], 1.0, 2.0, 120.0),
        ([13, 14, 15, 16], 0.35, 1.0, 135.0),
    ]

    fig, axes = plt.subplots(
        1, len(groups), figsize=(3.6 * len(groups) + 0.8, 4.2), squeeze=False
    )
    for ax, group in zip(axes[0], groups):
        values = group_values[group]
        sig_set = (significant_segments or {}).get(group, set())
        ax.set_aspect("equal")
        ax.axis("off")

        for seg_ids, r_in, r_out, start_deg in rings:
            n = len(seg_ids)
            for i, seg_id in enumerate(seg_ids):
                theta1 = start_deg - (i + 1) * 360.0 / n
                theta2 = start_deg - i * 360.0 / n
                val = values.get(seg_id)
                if seg_id == 17 or val is None or not np.isfinite(val):
                    color = (0.85, 0.85, 0.85, 1.0)
                else:
                    color = cmap(norm(float(val)))
                ax.add_patch(
                    Wedge(
                        (0, 0),
                        r_out,
                        theta1,
                        theta2,
                        width=r_out - r_in,
                        facecolor=color,
                        edgecolor="black",
                        linewidth=0.9,
                    )
                )
                mid_rad = np.deg2rad((theta1 + theta2) / 2.0)
                mid_r = (r_in + r_out) / 2.0
                star = "*" if seg_id in sig_set else ""
                label = (
                    f"{seg_id}{star}\n{float(val):.1f}"
                    if (val is not None and np.isfinite(val))
                    else str(seg_id)
                )
                ax.text(
                    mid_r * np.cos(mid_rad),
                    mid_r * np.sin(mid_rad),
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="black",
                )

        ax.add_patch(Circle((0, 0), 0.35, facecolor=(0.85, 0.85, 0.85, 1.0), edgecolor="black"))
        ax.text(0, 0, "17\nN/A", ha="center", va="center", fontsize=7.0)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        cnt = (group_counts or {}).get(group)
        ax.set_title(f"{group} (n={cnt})" if cnt is not None else group, fontsize=10.5)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes[0].tolist(), shrink=0.72, label=unit)
    fig.suptitle(f"{title} (* FDR q < 0.05 vs NOR)", fontsize=11.5)
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return dest
