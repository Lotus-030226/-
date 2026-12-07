"""Two QC figures for cmr diagnose: LV/RV volume versus phase, and an ED/ES montage of all slices.

Labels are Traditional Chinese. Matplotlib uses the Agg backend. Figures show the automatic segmentation
and are not verified. A missing value stays empty (NaN, no point), never zero.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

RV, MYO, LV = 1, 2, 3
COLORS = {RV: "#3b82f6", MYO: "#f59e0b", LV: "#ef4444"}  # same colours as the mask_overlay figure
INK = "#333333"
CJK_FONTS = ["PingFang TC", "Heiti TC", "Noto Sans CJK TC", "Noto Sans TC", "Microsoft JhengHei", "Arial Unicode MS"]
TWO_PHASE_NOTE = "僅有 ED 與 ES 兩個時相"
MONTAGE_TITLE = "ED／ES 各切片疊圖（供檢查分割品質）"
MAX_COLS = 8


def _rc() -> dict:
    have = {f.name for f in fm.fontManager.ttflist}
    families = [f for f in CJK_FONTS if f in have] + ["DejaVu Sans"]
    return {
        "font.family": "sans-serif",
        "font.sans-serif": families,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
    }


def structure_volumes_ml(masks: np.ndarray, spacing_mm: tuple[float, float, float], label: int) -> list[float]:
    """Volume of one label per phase in mL. masks has shape (i, j, k, t). An empty phase gives NaN."""
    sx, sy, sz = spacing_mm
    out: list[float] = []
    for t in range(masks.shape[3]):
        n = int(np.count_nonzero(masks[..., t] == label))
        out.append(n * sx * sy * sz / 1000.0 if n > 0 else float("nan"))
    return out


def _finite(v: float | None) -> bool:
    return v is not None and math.isfinite(float(v))


def plot_volume_curve(
    out_path: Path | str,
    *,
    phases: list[int],
    lv_ml: list[float],
    rv_ml: list[float] | None = None,
    ed_phase: int | None = None,
    es_phase: int | None = None,
    bsa_m2: float | None = None,
    case_id: str | None = None,
    two_phase: bool = False,
) -> Path:
    """Plots LV (and optional RV) cavity volume against phase number; marks ED and ES.

    With two_phase=True only the points at the given phases are drawn and no line joins them.
    """
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(phases, dtype=float)
    lv = np.asarray(lv_ml, dtype=float)
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.grid(True, color="#e4e4e4", linewidth=0.8)
        any_value = bool(np.isfinite(lv).any())
        if rv_ml is not None and np.isfinite(np.asarray(rv_ml, dtype=float)).any():
            rv = np.asarray(rv_ml, dtype=float)
            if two_phase:
                ax.plot(x, rv, linestyle="none", marker="o", markersize=6, color=COLORS[RV], alpha=0.45, label="右心室腔")
            else:
                ax.plot(x, rv, linestyle="--", linewidth=1.4, marker=".", color=COLORS[RV], alpha=0.5, label="右心室腔")
        if two_phase:
            ax.plot(x, lv, linestyle="none", marker="o", markersize=7, color=COLORS[LV], label="左心室腔")
        else:
            ax.plot(x, lv, linewidth=2.0, marker="o", markersize=3.5, color=COLORS[LV], label="左心室腔")

        mid = (float(np.nanmin(x)) + float(np.nanmax(x))) / 2.0 if x.size else 0.0

        def mark(phase: int | None, name: str, marker: str, dy: int) -> None:
            if phase is None:
                return
            idx = np.flatnonzero(x == phase)
            if idx.size == 0 or not np.isfinite(lv[idx[0]]):
                return
            val = float(lv[idx[0]])
            ax.axvline(phase, color="#9a9a9a", linestyle=":", linewidth=1.0)
            ax.plot([phase], [val], marker=marker, markersize=11, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=1.6, linestyle="none")
            text = f"{name}（第 {phase} 時相）\n{val:.0f} mL"
            if _finite(bsa_m2) and bsa_m2 > 0:
                text += f"\n指數 {val / bsa_m2:.0f} mL/m²"
            ax.annotate(text, (phase, val), textcoords="offset points",
                        xytext=(-8 if phase > mid else 8, dy), fontsize=9,
                        ha="right" if phase > mid else "left", va="bottom" if dy > 0 else "top", bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc"})

        mark(ed_phase, "ED", "s", 12)
        mark(es_phase, "ES", "D", -12)
        if not any_value:
            ax.text(0.5, 0.5, "無可用的左心室容積", transform=ax.transAxes, ha="center", va="center", color="#777777")
        if two_phase:
            ax.set_xticks(sorted({int(p) for p in phases}))
            ax.text(0.5, 0.97, TWO_PHASE_NOTE, transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#555555")
        ax.set_xlabel("心動週期時相（序號）")
        ax.set_ylabel("心室腔容積 (mL)")
        top = float(np.nanmax(lv)) if any_value else 100.0
        ax.set_ylim(0, top * 1.4)
        if not two_phase:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.margins(x=0.12 if two_phase else 0.04)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        head = "心室容積隨時相變化（自動分割）"
        ax.set_title(f"{head}　{case_id}" if case_id else head, loc="left", fontsize=12)
        fig.savefig(dest, dpi=110)
        plt.close(fig)
    return dest


def _crop_box(masks: list[np.ndarray], shape: tuple[int, int], margin: float = 0.35) -> tuple[slice, slice]:
    """Returns a square-ish crop around all non-zero mask voxels. Falls back to the full plane."""
    union = np.zeros(shape, dtype=bool)
    for m in masks:
        union |= np.any(m > 0, axis=2)
    if not union.any():
        return slice(0, shape[0]), slice(0, shape[1])
    ii, jj = np.where(union)
    out = []
    for lo, hi, n in ((ii.min(), ii.max(), shape[0]), (jj.min(), jj.max(), shape[1])):
        pad = int(max(6, (hi - lo + 1) * margin))
        out.append(slice(max(0, lo - pad), min(n, hi + 1 + pad)))
    return out[0], out[1]


def _draw_tile(ax, image2d: np.ndarray, mask2d: np.ndarray, aspect: float) -> None:
    lo, hi = np.percentile(image2d, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    ax.imshow(image2d.T, cmap="gray", origin="lower", vmin=lo, vmax=hi, aspect=aspect, interpolation="nearest")
    for label, color in COLORS.items():
        sel = mask2d == label
        if sel.any():  # an empty slice has no contour and must not warn
            ax.contour(sel.T.astype(float), levels=[0.5], colors=[color], linewidths=0.9, origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_slice_montage(
    out_path: Path | str,
    *,
    ed_image: np.ndarray,
    ed_mask: np.ndarray,
    es_image: np.ndarray | None = None,
    es_mask: np.ndarray | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
    ed_phase: int | None = None,
    es_phase: int | None = None,
    case_id: str | None = None,
) -> Path:
    """Gray image with RV, myocardium and LV contours for every short-axis slice: ED block, then ES block."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = int(ed_image.shape[2])
    cols = max(1, min(MAX_COLS, n))
    block_rows = math.ceil(n / cols)
    blocks = [("ED", ed_phase, ed_image, ed_mask)]
    if es_image is not None and es_mask is not None:
        blocks.append(("ES", es_phase, es_image, es_mask))
    aspect = float(spacing_mm[1] / spacing_mm[0]) if spacing_mm is not None and spacing_mm[0] > 0 else 1.0
    ys, xs = _crop_box([b[3] for b in blocks], ed_image.shape[:2])
    tile = 12.0 / cols
    rows = block_rows * len(blocks)
    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(rows, cols, figsize=(12.0, rows * (tile * 1.1) + 1.0), squeeze=False)
        for r, c in np.ndindex(rows, cols):
            axes[r, c].axis("off")
        for b, (name, phase, img, msk) in enumerate(blocks):
            for k in range(n):
                r, c = b * block_rows + k // cols, k % cols
                ax = axes[r, c]
                ax.axis("on")
                _draw_tile(ax, img[ys, xs, k], msk[ys, xs, k], aspect)
                ax.set_xlabel(f"切片 {k + 1}", fontsize=8, labelpad=2)
                if c == 0 and k // cols == 0:
                    ax.set_ylabel(f"{name}" + (f"（第 {phase} 時相）" if phase is not None else ""),
                                  fontsize=10)
        handles = [Line2D([0], [0], color=COLORS[k], lw=2, label=t) for k, t in ((RV, "右心室"), (MYO, "心肌"), (LV, "左心室腔"))]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        title = MONTAGE_TITLE + (f"　{case_id}" if case_id else "")
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
        fig.subplots_adjust(left=0.04, right=0.995, top=0.93 if rows > 2 else 0.88, bottom=0.07, wspace=0.04, hspace=0.35)
        fig.savefig(dest, dpi=90)
        plt.close(fig)
    return dest
