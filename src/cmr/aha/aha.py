"""AHA 16-segment ED reference construction and phase sector assignment."""
from __future__ import annotations

import numpy as np

from .config import AHAConfig
from .geometry import (
    circular_angle_difference_rad,
    enclosure_ratio,
    inplane_area_mm2,
    mask_centroid_world,
    polar_angles_world,
    rv_insertion_reference,
    slice_position_mm,
    smooth_rvip_angles,
    standard_angle,
)
from .models import QCEvent, SliceReference

LEVEL_SEGMENTS = {
    "basal": np.array([2, 3, 4, 5, 6, 1], dtype=np.int16),
    "mid": np.array([8, 9, 10, 11, 12, 7], dtype=np.int16),
    "apical": np.array([14, 15, 16, 13], dtype=np.int16),
}


def _level_from_z(z_norm: float, config: AHAConfig) -> str:
    if z_norm <= config.apical_max:
        return "apical"
    if z_norm <= config.mid_max:
        return "mid"
    return "basal"


def _assign_sector(standard_angles: np.ndarray, level: str) -> np.ndarray:
    segment_ids = LEVEL_SEGMENTS[level]
    n = len(segment_ids)
    sector = np.floor(standard_angles / (2 * np.pi / n)).astype(int)
    sector = np.clip(sector, 0, n - 1)
    return segment_ids[sector]


def build_ed_reference(
    ed_mask: np.ndarray,
    affine: np.ndarray,
    config: AHAConfig | None = None,
) -> tuple[list[SliceReference], list[QCEvent]]:
    """Builds ED anatomical references with slice QC, RVIP smoothing, and level splits."""
    cfg = config or AHAConfig()
    qc: list[QCEvent] = []
    area_per_pixel = inplane_area_mm2(affine)
    candidates: list[dict] = []

    for k in range(ed_mask.shape[2]):
        sl = ed_mask[:, :, k]
        lv = sl == 3
        myo = sl == 2

        lv_area = float(lv.sum() * area_per_pixel)
        myo_area = float(myo.sum() * area_per_pixel)
        enc = enclosure_ratio(lv, myo) if lv.any() else 0.0

        if (
            lv_area < cfg.min_lv_area_mm2
            or myo_area < cfg.min_myo_area_mm2
            or enc < cfg.min_myo_enclosure_ratio
        ):
            continue

        centroid = mask_centroid_world(lv, k, affine)
        rvip = rv_insertion_reference(
            sl, k, affine, centroid, cfg.rvip_max_contact_distance_mm
        )
        if rvip is None:
            qc.append(
                QCEvent(
                    code="AHA_RVIP_NOT_FOUND",
                    severity="fail",
                    phase="ED",
                    slice_or_segment=f"slice_{k}",
                    message="RV insertion points could not be estimated reliably.",
                )
            )
            continue

        if rvip["confidence"] < cfg.rvip_min_confidence:
            qc.append(
                QCEvent(
                    code="AHA_RVIP_LOW_CONFIDENCE",
                    severity="warn",
                    phase="ED",
                    slice_or_segment=f"slice_{k}",
                    message=(
                        f"RV insertion geometry has low confidence ({rvip['confidence']:.2f}); "
                        "neighbouring ED slices contribute to orientation smoothing."
                    ),
                )
            )

        candidates.append(
            {
                "k": k,
                "position_mm": slice_position_mm(k, affine),
                "centroid": centroid,
                "rvip": rvip,
                "lv_area": lv_area,
                "myo_area": myo_area,
                "enc": enc,
            }
        )

    if len(candidates) < 3:
        raise RuntimeError(f"Need at least 3 valid ED AHA slices; found {len(candidates)}")

    candidates.sort(key=lambda x: x["position_mm"])

    for i in range(1, len(candidates)):
        previous = candidates[i - 1]
        current = candidates[i]
        diff_rad = circular_angle_difference_rad(
            previous["rvip"]["zero_angle_rad"],
            current["rvip"]["zero_angle_rad"],
        )
        diff_deg = float(np.degrees(diff_rad))
        if diff_deg > cfg.rvip_max_inter_slice_angle_jump_deg:
            qc.append(
                QCEvent(
                    code="AHA_RVIP_ANGLE_JUMP",
                    severity="warn",
                    phase="ED",
                    slice_or_segment=f"slice_{current['k']}",
                    message=(
                        f"Raw RVIP orientation changed {diff_deg:.1f} degrees "
                        "from the previous valid slice."
                    ),
                )
            )

    smoothed_angles = smooth_rvip_angles(candidates, radius=cfg.rvip_smoothing_radius)

    n_end = min(2, max(1, len(candidates) // 3))
    low_area = np.mean([x["lv_area"] for x in candidates[:n_end]])
    high_area = np.mean([x["lv_area"] for x in candidates[-n_end:]])
    apex_is_low = low_area <= high_area

    positions = np.array([x["position_mm"] for x in candidates])
    pmin = float(positions.min())
    pmax = float(positions.max())
    extent = pmax - pmin
    if extent <= 0:
        raise RuntimeError("Invalid physical base-to-apex extent.")

    references: list[SliceReference] = []
    for x, smoothed_angle in zip(candidates, smoothed_angles):
        if apex_is_low:
            z_norm = (x["position_mm"] - pmin) / extent
        else:
            z_norm = (pmax - x["position_mm"]) / extent
        level = _level_from_z(float(z_norm), cfg)
        references.append(
            SliceReference(
                k=x["k"],
                position_mm=float(x["position_mm"]),
                level=level,
                z_norm=float(z_norm),
                centroid_world=tuple(map(float, x["centroid"])),
                anterior_rvip_ij=tuple(map(float, x["rvip"]["anterior_ij"])),
                inferior_rvip_ij=tuple(map(float, x["rvip"]["inferior_ij"])),
                rvip_raw_angle_rad=float(x["rvip"]["zero_angle_rad"]),
                rvip_smoothed_angle_rad=float(smoothed_angle),
                rvip_confidence=float(x["rvip"]["confidence"]),
                zero_angle_rad=float(smoothed_angle),
                angle_sign=int(x["rvip"]["angle_sign"]),
                lv_area_mm2=float(x["lv_area"]),
                myo_area_mm2=float(x["myo_area"]),
                enclosure_ratio=float(x["enc"]),
            )
        )

    return references, qc


def label_phase(
    mask: np.ndarray,
    affine: np.ndarray,
    references: list[SliceReference],
    phase: str,
) -> tuple[np.ndarray, list[QCEvent]]:
    """Assigns AHA segment IDs 1..16 to myocardial voxels on ED-referenced slices."""
    labels = np.zeros(mask.shape, dtype=np.int16)
    qc: list[QCEvent] = []

    for ref in references:
        k = ref.k
        sl = mask[:, :, k]
        myo = sl == 2
        lv = sl == 3

        if not myo.any() or not lv.any():
            qc.append(
                QCEvent(
                    code="AHA_PHASE_SLICE_MISSING",
                    severity="unavailable",
                    phase=phase,
                    slice_or_segment=f"slice_{k}",
                    message="LV or myocardium is missing on an ED-referenced AHA slice.",
                )
            )
            continue

        centroid = mask_centroid_world(lv, k, affine)
        ij = np.argwhere(myo)
        raw_angles = polar_angles_world(ij, k, affine, centroid)
        angles = standard_angle(raw_angles, ref.zero_angle_rad, ref.angle_sign)
        segment_ids = _assign_sector(angles, ref.level)
        labels[ij[:, 0], ij[:, 1], k] = segment_ids

    return labels, qc
