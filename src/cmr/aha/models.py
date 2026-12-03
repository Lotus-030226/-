"""Data models for AHA slice references and QC events."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class QCEvent:
    """Structured AHA quality-control event."""

    code: str
    severity: str
    phase: str
    slice_or_segment: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class SliceReference:
    """ED anatomical reference for one short-axis slice."""

    k: int
    position_mm: float
    level: str
    z_norm: float
    centroid_world: tuple[float, float, float]
    anterior_rvip_ij: tuple[float, float]
    inferior_rvip_ij: tuple[float, float]
    rvip_raw_angle_rad: float
    rvip_smoothed_angle_rad: float
    rvip_confidence: float
    zero_angle_rad: float
    angle_sign: int  # +1 = CCW, -1 = CW
    lv_area_mm2: float
    myo_area_mm2: float
    enclosure_ratio: float
