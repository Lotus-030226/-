"""Configuration for AHA 16-segment mapping and slice QC."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AHAConfig:
    """Thresholds and geometry parameters for AHA mapping."""

    min_lv_area_mm2: float = 25.0
    min_myo_area_mm2: float = 25.0
    min_myo_enclosure_ratio: float = 0.80

    rvip_max_contact_distance_mm: float = 3.0
    rvip_min_confidence: float = 0.60
    rvip_max_inter_slice_angle_jump_deg: float = 35.0
    rvip_smoothing_radius: int = 1

    # apex = 0, base = 1
    apical_max: float = 1.0 / 3.0
    mid_max: float = 2.0 / 3.0

    min_segment_samples: int = 3
