"""Chooses ED and ES phases and guards the in-plane orientation of cine input with the model.

Array convention: array[i, j, k, t] with i = first image axis (DICOM column) and j = second
image axis (DICOM row). The model sees plane[i, j] as (height, width) on the 256 x 256 grid.

About the constants (all empirical, not validated limits):
- ACDC_ANGLE_RANGE_DEG = 110 to 250 and ACDC_ANGLE_MEDIAN_DEG = 154 come from the ACDC training masks.
  Basis: 100 cases, ED, middle slice. Minimum 117, median 154, maximum 245 degrees.
  Angle = atan2(dj, di) of the LV-to-RV vector.
- The range is symmetric around 180 degrees. A mirror image of a heart has the angle 360 - a,
  which is inside the range too. So the range, the model confidence, and the angle penalty
  cannot tell a heart from its mirror image.
- For DICOM, the header decides the mirror (see dicom_io: n . apex). The model chooses only
  among the 4 rotations of the allowed parity.
- Without a header decision, the model choice stays and the result is marked unverified.
- ANGLE_PENALTY = 0.05 per 90 degrees only separates rotations that are both inside the range.
- MIN_RING_FRACTION, MAX_LV_ECCENTRICITY, and the slice checks come from a few Sunnybrook series.
  They use shape numbers only, not Dice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any

import numpy as np
from scipy import ndimage
import torch

from cmr.seg.infer import UNetPredictor, prepare_volume

MIN_PHASES_FOR_CHOICE = 8
MAX_ES_ED_RATIO = 0.9

# LV-to-RV direction in array axes: angle = atan2(dj, di) of the vector from the LV centroid to the
# RV centroid on mid slices. Measured on the ACDC training masks (100 patients, ED, mid slice):
# minimum 117, median 154, maximum 245 degrees. The range below adds a small margin.
ACDC_ANGLE_RANGE_DEG = (110.0, 250.0)
ACDC_ANGLE_MEDIAN_DEG = 154.0
MIN_STRUCTURE_PIXELS = 40
MIN_RING_FRACTION = 0.6
MAX_LV_ECCENTRICITY = 1.4  # long axis / short axis of the LV cavity on a short-axis slice
ANGLE_PENALTY = 0.05  # cost of a 90 degree distance of the LV-to-RV angle from the ACDC median
LV, MYO, RV = 3, 2, 1

# All 8 flips and rotations by 90 degrees: (transpose, flip_i, flip_j).
TRANSFORMS: tuple[tuple[bool, bool, bool], ...] = tuple(itertools.product((False, True), repeat=3))


class OrientationError(ValueError):
    """Signals that no in-plane transform gives a plausible short-axis heart."""


class PhaseChoiceError(ValueError):
    """Signals that ED and ES cannot be chosen from the data."""


# ---------------------------------------------------------------------------
# In-plane transforms
# ---------------------------------------------------------------------------


def transform_name(t: tuple[bool, bool, bool]) -> str:
    """Returns a short readable name such as 'transpose+flip_i' or 'identity'."""
    names = [n for n, on in zip(("transpose", "flip_i", "flip_j"), t) if on]
    return "+".join(names) if names else "identity"


def apply_transform(arr: np.ndarray, t: tuple[bool, bool, bool]) -> np.ndarray:
    """Applies an in-plane transform to the first two axes. Transpose runs first, then the flips."""
    out = arr
    if t[0]:
        out = np.swapaxes(out, 0, 1)
    if t[1]:
        out = np.flip(out, axis=0)
    if t[2]:
        out = np.flip(out, axis=1)
    return np.ascontiguousarray(out)


def transform_spacing(spacing: tuple[float, float, float], t: tuple[bool, bool, bool]) -> tuple[float, float, float]:
    """Returns the voxel spacing after a transform (a transpose swaps the in-plane values)."""
    sx, sy, sz = spacing
    return (sy, sx, sz) if t[0] else (sx, sy, sz)


# ---------------------------------------------------------------------------
# Model passes
# ---------------------------------------------------------------------------


def _model_pass(
    predictor: UNetPredictor,
    volume: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (labels, max class probability), both (N, 256, 256), on the model grid."""
    inputs, _ = prepare_volume(volume, spacing, slice_context=predictor.slice_context)
    labels: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, inputs.shape[0], predictor.batch_size):
            batch = inputs[start : start + predictor.batch_size].to(predictor.device_cfg.device)
            soft = torch.softmax(predictor.model(batch).float(), dim=1)
            top, lab = soft.max(dim=1)
            labels.append(lab.to(torch.uint8).cpu().numpy())
            probs.append(top.cpu().numpy().astype(np.float32))
    return np.concatenate(labels, axis=0), np.concatenate(probs, axis=0)


@dataclass
class OrientationScore:
    """Holds the result of one in-plane transform on the mid slices."""

    transform: tuple[bool, bool, bool]
    confidence: float
    angle_deg: float | None
    ring_fraction: float | None
    lv_pixels: int
    valid: bool
    reason: str
    eccentricity: float | None = None

    @property
    def adjusted(self) -> float:
        """Returns the confidence minus the penalty for an unusual LV-to-RV angle."""
        angle_cost = 0.0
        if self.angle_deg is not None:
            diff = abs((self.angle_deg - ACDC_ANGLE_MEDIAN_DEG + 180.0) % 360.0 - 180.0)
            angle_cost = ANGLE_PENALTY * diff / 90.0
        return self.confidence - angle_cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform": transform_name(self.transform),
            "confidence": round(float(self.confidence), 4),
            "lv_rv_angle_deg": None if self.angle_deg is None else round(float(self.angle_deg), 1),
            "ring_fraction": None if self.ring_fraction is None else round(float(self.ring_fraction), 3),
            "lv_eccentricity": None if self.eccentricity is None else round(float(self.eccentricity), 2),
            "valid": bool(self.valid),
            "reason": self.reason,
        }


def _ring_fraction(lv: np.ndarray, myo: np.ndarray) -> float:
    """Returns the fraction of the 1-pixel shell around the LV cavity that is myocardium."""
    shell = ndimage.binary_dilation(lv) & ~lv
    n = int(shell.sum())
    return float((shell & myo).sum()) / n if n else 0.0


def _eccentricity(mask: np.ndarray) -> float:
    """Returns the ratio of the long to the short principal axis of a binary shape."""
    pts = np.argwhere(mask).astype(float)
    if len(pts) < 3:
        return float("inf")
    eig = np.linalg.eigvalsh(np.cov(pts.T))
    return float(math.sqrt(max(eig[1], 1e-9) / max(eig[0], 1e-9)))


def _score_labels(
    labels: np.ndarray,
    probs: np.ndarray,
    slices: list[int],
    transform: tuple[bool, bool, bool],
) -> OrientationScore:
    fg_conf: list[float] = []
    vectors: list[np.ndarray] = []
    rings: list[float] = []
    eccs: list[float] = []
    lv_total = 0
    for k in slices:
        lab, pr = labels[k], probs[k]
        fg = lab > 0
        if fg.any():
            fg_conf.append(float(pr[fg].mean()))
        lv, myo, rv = lab == LV, lab == MYO, lab == RV
        lv_total += int(lv.sum())
        if lv.sum() >= MIN_STRUCTURE_PIXELS and myo.sum() >= MIN_STRUCTURE_PIXELS:
            rings.append(_ring_fraction(lv, myo))
            eccs.append(_eccentricity(lv))
        if lv.sum() >= MIN_STRUCTURE_PIXELS and rv.sum() >= MIN_STRUCTURE_PIXELS:
            v = np.argwhere(rv).mean(axis=0) - np.argwhere(lv).mean(axis=0)
            norm = float(np.linalg.norm(v))
            if norm > 0:
                vectors.append(v / norm)
    confidence = float(np.mean(fg_conf)) if fg_conf else 0.0
    ring = float(np.mean(rings)) if rings else None
    ecc = float(np.median(eccs)) if eccs else None
    angle = None
    if vectors:
        m = np.mean(vectors, axis=0)
        angle = float(math.degrees(math.atan2(m[1], m[0])) % 360.0)
    reason = "ok"
    if not rings:
        reason = "no_lv_with_myocardium"
    elif not vectors:
        reason = "no_rv_next_to_lv"
    elif ring is not None and ring < MIN_RING_FRACTION:
        reason = "lv_not_enclosed_by_myocardium"
    elif ecc is not None and ecc > MAX_LV_ECCENTRICITY:
        reason = "lv_not_round"
    elif angle is not None and not ACDC_ANGLE_RANGE_DEG[0] <= angle <= ACDC_ANGLE_RANGE_DEG[1]:
        reason = "lv_rv_direction_out_of_range"
    return OrientationScore(
        transform=transform,
        confidence=confidence,
        angle_deg=angle,
        ring_fraction=ring,
        lv_pixels=lv_total,
        valid=reason == "ok",
        reason=reason,
        eccentricity=ecc,
    )


def is_mirror(t: tuple[bool, bool, bool]) -> bool:
    """Returns True if the transform contains a mirror (an odd number of flips and transposes)."""
    return sum(t) % 2 == 1


def allowed_transforms(mirror: bool | None) -> tuple[tuple[bool, bool, bool], ...]:
    """Returns the 4 rotations (mirror False), the 4 mirrored variants (True), or all 8 (None)."""
    if mirror is None:
        return TRANSFORMS
    return tuple(t for t in TRANSFORMS if is_mirror(t) == mirror)


def orientation_search(
    predictor: UNetPredictor,
    data: np.ndarray,
    spacing: tuple[float, float, float],
    transforms: tuple[tuple[bool, bool, bool], ...] = TRANSFORMS,
) -> list[OrientationScore]:
    """Scores in-plane transforms on the mid slices of two phases of a 4D volume."""
    n_t = data.shape[3]
    phases = sorted({0, n_t // 3}) if n_t > 1 else [0]
    scores: list[OrientationScore] = []
    for t in transforms:
        sp = transform_spacing(spacing, t)
        all_labels: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        for ph in phases:
            lab, pr = _model_pass(predictor, apply_transform(data[..., ph], t), sp)
            all_labels.append(lab)
            all_probs.append(pr)
        n_k = all_labels[0].shape[0]
        mid = [k for k in (n_k // 2 - 1, n_k // 2, n_k // 2 + 1) if 0 <= k < n_k]
        labels = np.concatenate(all_labels, axis=0)
        probs = np.concatenate(all_probs, axis=0)
        slices = [p * n_k + k for p in range(len(phases)) for k in mid]
        scores.append(_score_labels(labels, probs, slices, t))
    return scores


def choose_orientation(
    predictor: UNetPredictor,
    data: np.ndarray,
    spacing: tuple[float, float, float],
    mirror: bool | None = None,
) -> tuple[tuple[bool, bool, bool], list[OrientationScore]]:
    """Picks the transform with the highest adjusted confidence among the plausible ones.
    
    mirror restricts the search: rotations only (False), mirrored variants only (True), or all (None).
    Raises OrientationError if no transform gives a plausible short-axis heart.
    """
    scores = orientation_search(predictor, data, spacing, allowed_transforms(mirror))
    valid = [s for s in scores if s.valid]
    if not valid:
        detail = "; ".join(
            f"{transform_name(s.transform)}={s.reason}"
            + (f" (LV eccentricity {s.eccentricity:.2f}, limit {MAX_LV_ECCENTRICITY})" if s.reason == "lv_not_round" and s.eccentricity else "")
            for s in scores
        )
        raise OrientationError(
            "No in-plane orientation gives a plausible short-axis heart (LV with myocardium ring and RV on "
            f"the expected side). Per transform: {detail}. Check that the series is a short-axis cine. "
            "If it is, pass --orientation-guard off to skip this check (the AHA result is then marked unverified)."
        )
    best = max(valid, key=lambda s: s.adjusted)
    return best.transform, scores


# ---------------------------------------------------------------------------
# Series check on all slices
# ---------------------------------------------------------------------------

MIN_LV_SLICES = 4
MAX_SLICE_ECCENTRICITY = 1.5
MIN_ROUND_SLICE_FRACTION = 0.6


@dataclass
class SeriesCheck:
    """Holds the shape check of a stack on all slices: LV roundness. area_trend is for the report only.
    
    The area trend cannot separate stacks. On real short-axis stacks that reach beyond the base,
    the area rises and falls (rank correlation 0.38 and 0.48). A long-axis stack behaves the same (0.09).
    Only the axis prior and the roundness separate stacks.
    """

    ok: bool
    reason: str
    confidence: float
    transform: tuple[bool, bool, bool] | None
    round_fraction: float | None = None
    area_trend: float | None = None


def stack_shape_check(labels: np.ndarray) -> tuple[bool, str, float | None, float | None]:
    """Checks LV roundness on all slices of a stack of predicted label planes (N, H, W).
    
    Returns (ok, reason, round slice fraction, area trend). The area trend is for the report only.
    """
    areas, eccs = [], []
    for k in range(labels.shape[0]):
        lv = labels[k] == LV
        if lv.sum() >= MIN_STRUCTURE_PIXELS:
            areas.append((k, float(lv.sum())))
            eccs.append(_eccentricity(lv))
    if len(areas) < MIN_LV_SLICES:
        return False, "too_few_slices_with_lv", None, None
    round_fraction = float(np.mean([e <= MAX_SLICE_ECCENTRICITY for e in eccs]))
    ks, ar = np.array([a[0] for a in areas], float), np.array([a[1] for a in areas], float)
    rho = 0.0
    if ar.std() > 0:
        rho = float(np.corrcoef(np.argsort(np.argsort(ks)), np.argsort(np.argsort(ar)))[0, 1])
    if round_fraction < MIN_ROUND_SLICE_FRACTION:
        return False, "lv_not_round_on_most_slices", round_fraction, rho
    return True, "ok", round_fraction, rho


def series_model_check(
    predictor: UNetPredictor,
    data: np.ndarray,
    spacing: tuple[float, float, float],
    mirror: bool | None,
) -> SeriesCheck:
    """Checks a candidate stack with the model: mid-slice structure check, then roundness on all slices."""
    try:
        transform, scores = choose_orientation(predictor, data, spacing, mirror)
    except OrientationError as exc:
        return SeriesCheck(False, str(exc).split(".")[0], 0.0, None)
    best = max((x for x in scores if x.valid), key=lambda x: x.adjusted)
    labels, _ = _model_pass(predictor, apply_transform(data[..., 0], transform), transform_spacing(spacing, transform))
    ok, reason, frac, rho = stack_shape_check(labels)
    return SeriesCheck(ok, reason, best.confidence, transform, frac, rho)


# ---------------------------------------------------------------------------
# ED and ES
# ---------------------------------------------------------------------------


def predict_all_phases(
    predictor: UNetPredictor,
    data: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Predicts the native-grid mask of every phase. Returns a uint8 array (i, j, k, t)."""
    masks = np.zeros(data.shape, dtype=np.uint8)
    for t in range(data.shape[3]):
        masks[..., t], _ = predictor.predict(data[..., t], spacing)
    return masks


def lv_cavity_volumes_ml(masks: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Returns the LV cavity volume per phase in mL: LV area times slice step, summed over the slices."""
    sx, sy, sz = spacing
    counts = (masks == LV).sum(axis=(0, 1, 2)).astype(float)
    return counts * sx * sy * sz / 1000.0


@dataclass
class PhaseChoice:
    """Holds the ED and ES phase indices (0-based) and the way the code chose them."""

    ed: int
    es: int | None
    source: str  # "auto", "user", or "single_phase"
    reliable: bool
    es_ed_ratio: float | None
    lv_volumes_ml: list[float] = field(default_factory=list)
    reason: str = "ok"


def choose_ed_es(
    lv_volumes_ml: np.ndarray,
    *,
    ed: int | None = None,
    es: int | None = None,
    strict: bool = True,
) -> PhaseChoice:
    """Chooses ED as the largest LV volume and ES as the smallest.

    ed and es are optional 0-based user hints.
    If the automatic choice is not reliable and the hints do not cover it, the function acts by mode.
    In strict mode, it raises PhaseChoiceError. Otherwise it returns reliable=False.
    """
    vols = np.asarray(lv_volumes_ml, dtype=float)
    n = int(vols.shape[0])
    for name, val in (("ed", ed), ("es", es)):
        if val is not None and not 0 <= val < n:
            raise PhaseChoiceError(f"--{name} must be between 1 and {n} for this input")
    if n == 1:
        if es is not None:
            raise PhaseChoiceError("A single-phase input has no ES phase")
        return PhaseChoice(0, None, "single_phase", True, None, [float(vols[0])], "single_phase_ed_only")
    if ed is not None and es is not None:
        if ed == es:
            raise PhaseChoiceError("--ed and --es must be different phases")
        ratio = float(vols[es] / vols[ed]) if vols[ed] > 0 else None
        return PhaseChoice(ed, es, "user", True, ratio, [float(v) for v in vols], "user_hint")

    auto_ed, auto_es = int(np.argmax(vols)), int(np.argmin(vols))
    ratio = float(vols[auto_es] / vols[auto_ed]) if vols[auto_ed] > 0 else None
    reason = "ok"
    if n < MIN_PHASES_FOR_CHOICE:
        reason = f"fewer_than_{MIN_PHASES_FOR_CHOICE}_phases"
    elif vols[auto_ed] <= 0:
        reason = "no_lv_cavity_found"
    elif ratio is None or ratio >= MAX_ES_ED_RATIO:
        reason = f"es_ed_volume_ratio_not_below_{MAX_ES_ED_RATIO}"
    if reason != "ok":
        if not strict:
            return PhaseChoice(auto_ed, auto_es, "auto", False, ratio, [float(v) for v in vols], reason)
        raise PhaseChoiceError(
            f"Phase choice not reliable ({reason}; ES/ED ratio {ratio if ratio is None else round(ratio, 3)}). "
            "Pass --ed and --es (1-based phase numbers)."
        )
    final_ed = auto_ed if ed is None else ed
    final_es = auto_es if es is None else es
    if final_ed == final_es:
        raise PhaseChoiceError("--ed and --es must be different phases")
    return PhaseChoice(
        final_ed,
        final_es,
        "auto" if ed is None and es is None else "user",
        True,
        ratio,
        [float(v) for v in vols],
        "ok",
    )
