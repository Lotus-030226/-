"""Short-axis geometry, RV insertion point (RVIP) estimation, and circular smoothing."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree


def inplane_basis(affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns an orthonormal in-plane basis (e1, e2) and k-aligned slice normal."""
    a = affine[:3, 0].astype(float)
    b = affine[:3, 1].astype(float)
    c = affine[:3, 2].astype(float)

    norm_a = np.linalg.norm(a)
    if norm_a <= 0:
        raise ValueError("Invalid affine: zero-length i-axis.")
    e1 = a / norm_a

    b_orthogonal = b - np.dot(b, e1) * e1
    norm_b = np.linalg.norm(b_orthogonal)
    if norm_b <= 0:
        raise ValueError("Invalid affine: i/j axes are degenerate.")
    e2 = b_orthogonal / norm_b

    normal = np.cross(e1, e2)
    normal_norm = np.linalg.norm(normal)
    if normal_norm <= 0:
        raise ValueError("Invalid affine: cannot determine slice normal.")
    normal = normal / normal_norm

    c_norm = np.linalg.norm(c)
    if c_norm <= 0:
        raise ValueError("Invalid affine: zero-length k-axis.")
    slice_direction = c / c_norm
    if np.dot(normal, slice_direction) < 0:
        normal = -normal

    return e1, e2, normal


def inplane_area_mm2(affine: np.ndarray) -> float:
    """Returns physical in-plane pixel area in mm^2."""
    return float(np.linalg.norm(np.cross(affine[:3, 0], affine[:3, 1])))


def ij_to_world(ij: np.ndarray, k: int, affine: np.ndarray) -> np.ndarray:
    """Converts 2D voxel indices (N, 2) on slice k to 3D physical coordinates."""
    ij_arr = np.asarray(ij, dtype=float)
    voxels = np.c_[ij_arr[:, 0], ij_arr[:, 1], np.full(len(ij_arr), k), np.ones(len(ij_arr))]
    return (affine @ voxels.T).T[:, :3]


def mask_centroid_world(mask2d: np.ndarray, k: int, affine: np.ndarray) -> np.ndarray | None:
    """Returns the physical centroid (x, y, z) of a 2D boolean mask."""
    ij = np.argwhere(mask2d)
    if len(ij) == 0:
        return None
    world = ij_to_world(ij, k, affine)
    return world.mean(axis=0)


def polar_angles_world(
    ij: np.ndarray,
    k: int,
    affine: np.ndarray,
    centroid_world: np.ndarray,
) -> np.ndarray:
    """Compute in-plane polar angles around centroid_world in physical space."""
    points = ij_to_world(ij, k, affine)
    e1, e2, _ = inplane_basis(affine)
    vectors = points - centroid_world
    x = vectors @ e1
    y = vectors @ e2
    return np.arctan2(y, x)


def slice_position_mm(k: int, affine: np.ndarray) -> float:
    """Returns physical coordinate of slice k along the slice normal."""
    _, _, normal = inplane_basis(affine)
    point = (affine @ np.array([0.0, 0.0, float(k), 1.0]))[:3]
    return float(np.dot(point, normal))


def enclosure_ratio(lv: np.ndarray, myo: np.ndarray) -> float:
    """Fraction of LV boundary pixels adjacent to myocardium."""
    lv_boundary = lv & ~binary_erosion(lv)
    count = int(lv_boundary.sum())
    if count == 0:
        return 0.0
    touched = binary_dilation(myo) & lv_boundary
    return float(touched.sum() / count)


def _boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask)


def compute_rvip_confidence(contact_ratio: float, angular_separation_deg: float) -> float:
    """Computes engineering QC score in [0, 1] for RVIP geometry."""
    contact_score = np.clip(contact_ratio / 0.25, 0.0, 1.0)
    separation_score = np.clip(angular_separation_deg / 90.0, 0.0, 1.0)
    confidence = np.sqrt(contact_score * separation_score)
    return float(np.clip(confidence, 0.0, 1.0))


def rv_insertion_reference(
    mask2d: np.ndarray,
    k: int,
    affine: np.ndarray,
    centroid_world: np.ndarray,
    max_contact_distance_mm: float,
) -> dict[str, Any] | None:
    """Estimates anterior and inferior RV insertion points from mask geometry."""
    rv = mask2d == 1
    myo = mask2d == 2
    if not rv.any() or not myo.any():
        return None

    myo_ij = np.argwhere(_boundary(myo))
    rv_ij = np.argwhere(_boundary(rv))
    if len(myo_ij) < 4 or len(rv_ij) < 4:
        return None

    myo_world = ij_to_world(myo_ij, k, affine)
    rv_world = ij_to_world(rv_ij, k, affine)
    distances, _ = cKDTree(rv_world).query(myo_world, k=1)
    contact_idx = np.flatnonzero(distances <= max_contact_distance_mm)
    if len(contact_idx) < 4:
        return None

    contact_ij = myo_ij[contact_idx]
    angles = polar_angles_world(contact_ij, k, affine, centroid_world)

    order = np.argsort(angles)
    sorted_angles = angles[order]
    wrapped = np.r_[sorted_angles, sorted_angles[0] + 2 * np.pi]
    gaps = np.diff(wrapped)
    largest_gap = int(np.argmax(gaps))

    i0 = order[(largest_gap + 1) % len(order)]
    i1 = order[largest_gap]
    endpoints_ij = np.vstack([contact_ij[i0], contact_ij[i1]])
    endpoints_world = ij_to_world(endpoints_ij, k, affine)

    # NIfTI RAS+: +Y is anterior.
    anterior_index = int(np.argmax(endpoints_world[:, 1]))
    inferior_index = 1 - anterior_index

    anterior_ij = endpoints_ij[anterior_index : anterior_index + 1]
    inferior_ij = endpoints_ij[inferior_index : inferior_index + 1]
    anterior_angle = float(polar_angles_world(anterior_ij, k, affine, centroid_world)[0])
    inferior_angle = float(polar_angles_world(inferior_ij, k, affine, centroid_world)[0])

    endpoint_distance_mm = float(np.linalg.norm(endpoints_world[0] - endpoints_world[1]))
    contact_ratio = float(len(contact_idx) / len(myo_ij))
    angular_separation_rad = float(
        abs(np.arctan2(np.sin(inferior_angle - anterior_angle), np.cos(inferior_angle - anterior_angle)))
    )
    angular_separation_deg = float(np.degrees(angular_separation_rad))
    confidence = compute_rvip_confidence(
        contact_ratio=contact_ratio,
        angular_separation_deg=angular_separation_deg,
    )

    ccw_difference = (inferior_angle - anterior_angle) % (2 * np.pi)
    angle_sign = 1 if ccw_difference <= np.pi else -1

    return {
        "anterior_world": endpoints_world[anterior_index],
        "inferior_world": endpoints_world[inferior_index],
        "anterior_ij": endpoints_ij[anterior_index].astype(float),
        "inferior_ij": endpoints_ij[inferior_index].astype(float),
        "zero_angle_rad": anterior_angle,
        "angle_sign": angle_sign,
        "confidence": confidence,
        "endpoint_distance_mm": endpoint_distance_mm,
        "contact_ratio": contact_ratio,
        "angular_separation_deg": angular_separation_deg,
    }


def circular_weighted_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    """Computes weighted circular mean in radians."""
    ang = np.asarray(angles, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(ang) == 0:
        raise ValueError("No angles provided.")
    if np.all(w <= 0):
        w = np.ones_like(w)
    x = np.sum(w * np.cos(ang))
    y = np.sum(w * np.sin(ang))
    return float(np.arctan2(y, x))


def circular_angle_difference_rad(a: float, b: float) -> float:
    """Returns shortest unsigned angular difference in radians."""
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def smooth_rvip_angles(candidates: list[dict[str, Any]], radius: int = 1) -> list[float]:
    """Applies confidence-weighted inter-slice circular smoothing."""
    result: list[float] = []
    for i in range(len(candidates)):
        start = max(0, i - radius)
        stop = min(len(candidates), i + radius + 1)
        neighbours = candidates[start:stop]
        angles = np.array([x["rvip"]["zero_angle_rad"] for x in neighbours])
        weights = np.array([max(x["rvip"]["confidence"], 1e-3) for x in neighbours])
        result.append(circular_weighted_mean(angles, weights))
    return result


def standard_angle(raw_angle: np.ndarray, zero_angle: float, sign: int) -> np.ndarray:
    """Converts physical polar angle to standardized AHA angle in [0, 2*pi)."""
    return (sign * (raw_angle - zero_angle)) % (2 * np.pi)
