"""Provides the inspect step of a DICOM upload: series, phases, slices, small thumbnails and the automatic ED and ES choice.

The user picks the ED and ES frames (1-based) on the intake page from this data. Nothing here goes to a language
model. The output holds no UID, no series description, no file name and no patient tag: a series is known by its
short hash label (for example "s-3f9a1c"), which run_diagnose accepts as series_uid.
"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cmr.data import dicom_io

logger = logging.getLogger("cmr.web")

THUMB_PX = 96  # longest side of one thumbnail
MAX_THUMBS = 80  # a cine with more phases gets no thumbnails above this count (the sliders still work)


class InspectError(ValueError):
    """The upload cannot be read as a short-axis cine. code is a fixed code; the message is safe to show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _png_data_uri(img: np.ndarray) -> str:
    from PIL import Image

    pil = Image.fromarray(img, mode="L")
    h, w = img.shape
    scale = THUMB_PX / max(h, w)
    if scale < 1:
        pil = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def thumbnails(data: np.ndarray) -> list[str]:
    """Returns one PNG data URI per phase: the middle slice, in the DICOM display order (rows down, columns right)."""
    k = data.shape[2] // 2
    mid = data[:, :, k, :].astype(np.float32)  # (i=col, j=row, t)
    lo, hi = np.percentile(mid, 1.0), np.percentile(mid, 99.5)
    scale = 255.0 / (hi - lo) if hi > lo else 0.0
    out = []
    for t in range(mid.shape[2]):
        img = np.clip((mid[:, :, t].T - lo) * scale, 0, 255).astype(np.uint8)
        out.append(_png_data_uri(img))
    return out


def _series_row(s: dicom_io.SeriesInfo) -> dict[str, Any]:
    return {"id": s.label, "phases": int(s.n_phases), "slices": int(s.n_positions)}


AutoFn = Callable[[dicom_io.CineVolume, dicom_io.SeriesInfo], "dict[str, Any] | None"]


def inspect_dicom(path: Path | str, *, series: str | None = None, auto_fn: AutoFn | None = None) -> dict[str, Any]:
    """Reads a DICOM upload (zip, folder or files).

    The function returns the series list. For one chosen series, it also returns the frames.

    Result keys:
      series    candidate short-axis cine series: id (hash label), phases, slices
      chosen    the id of the inspected series, or None when the user must pick one first
      frames    for the chosen series:
                n_phases, n_slices, thumbs (data URIs),
                auto ({ed, es, reliable} 1-based, or None),
                auto_note (a fixed code when there is no automatic choice)
    """
    try:
        source, cat = dicom_io.open_catalogue(path)
    except dicom_io.UnsafePathError:
        raise InspectError("UNSAFE_PATH", "壓縮檔內有不安全的路徑") from None
    except (ValueError, OSError, ImportError):
        raise InspectError("NOT_DICOM", "無法讀取上傳的 DICOM 檔案") from None
    try:
        cands = cat.candidates()
        rows = [_series_row(s) for s in cands]
        if not cands:
            raise InspectError("NO_CINE_SERIES", "找不到短軸 cine 序列（至少 5 個切片位置與 8 個時相）")
        try:
            choice = dicom_io.choose_series(cat, series)
        except dicom_io.NoCineSeriesError:
            if series is not None:
                raise InspectError("SERIES_NOT_FOUND", "找不到選擇的序列") from None
            raise InspectError("NO_CINE_SERIES", "找不到短軸 cine 序列，或序列來自不同的檢查") from None
        if len(choice.candidates) != 1:
            # Two or more short-axis candidates: the user picks one. The geometry order is kept (best first).
            order = {s.uid: i for i, s in enumerate(choice.candidates)}
            rows.sort(key=lambda r: next((order[s.uid] for s in cands if s.label == r["id"] and s.uid in order), 99))
            return {"series": rows, "chosen": None, "frames": None}
        chosen = choice.candidates[0]
        try:
            vol = dicom_io.build_volume(source, chosen, "inspect")
        except dicom_io.VolumeBuildError:
            raise InspectError("VOLUME_BUILD_FAILED", "無法組成影像體積（切片缺漏或時相數不一致）") from None
        thumbs = thumbnails(vol.data) if vol.n_phases <= MAX_THUMBS else []
        auto, note = None, "NO_MODEL"
        if auto_fn is not None:
            try:
                auto = auto_fn(vol, chosen)
                note = None if auto else "AUTO_FAILED"
            except Exception as exc:  # noqa: BLE001 - the user can still choose the frames
                logger.warning("inspect auto choice failed: %s", type(exc).__name__)
                auto, note = None, "AUTO_FAILED"
        return {
            "series": rows,
            "chosen": chosen.label,
            "frames": {"n_phases": vol.n_phases, "n_slices": vol.n_slices, "thumbs": thumbs, "auto": auto,
                       "auto_note": note},
        }
    finally:
        source.close()


def model_auto_fn(predictor: Any) -> AutoFn:
    """Returns an auto_fn that runs the pipeline's ED and ES choice (orientation guard, all phases, LV volumes)."""

    def run(vol: dicom_io.CineVolume, series: dicom_io.SeriesInfo) -> dict[str, Any] | None:
        from cmr.data.phase_select import (
            apply_transform,
            choose_ed_es,
            choose_orientation,
            lv_cavity_volumes_ml,
            predict_all_phases,
            transform_spacing,
        )

        transform, _ = choose_orientation(predictor, vol.data, vol.spacing_mm, dicom_io.mirror_needed(series.n_dot_apex))
        data = apply_transform(vol.data, transform)
        spacing = transform_spacing(vol.spacing_mm, transform)
        masks = predict_all_phases(predictor, data, spacing)
        choice = choose_ed_es(lv_cavity_volumes_ml(masks, spacing), strict=False)
        if choice.es is None:
            return None
        return {"ed": int(choice.ed) + 1, "es": int(choice.es) + 1, "reliable": bool(choice.reliable)}

    return run
