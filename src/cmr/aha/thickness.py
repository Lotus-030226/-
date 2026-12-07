"""2D Laplace streamline myocardial thickness estimator and nearest-boundary baseline."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    map_coordinates,
)
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .geometry import ij_to_world
from .models import SliceReference


def _inplane_spacing_mm(affine: np.ndarray) -> tuple[float, float]:
    """Returns physical voxel spacing for the two in-plane axes."""
    axis_i = affine[:3, 0].astype(float)
    axis_j = affine[:3, 1].astype(float)
    spacing_i = float(np.linalg.norm(axis_i))
    spacing_j = float(np.linalg.norm(axis_j))
    if spacing_i <= 0.0 or spacing_j <= 0.0:
        raise ValueError("Invalid affine: non-positive in-plane spacing.")
    cosine = float(np.dot(axis_i, axis_j) / (spacing_i * spacing_j))
    if abs(cosine) > 1e-3:
        raise ValueError("Laplace 2D requires approximately orthogonal in-plane affine axes.")
    return spacing_i, spacing_j


def _laplace_boundaries(mask2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Determines LV endocardial and epicardial myocardial boundaries."""
    lv = mask2d == 3
    myo = mask2d == 2
    if not lv.any():
        raise ValueError("LV cavity is missing.")
    if not myo.any():
        raise ValueError("LV myocardium is missing.")

    endocardium = myo & binary_dilation(lv)
    myo_boundary = myo & ~binary_erosion(myo)
    epicardium = myo_boundary & ~endocardium

    if not endocardium.any():
        raise ValueError("Endocardial boundary could not be determined.")
    if not epicardium.any():
        raise ValueError("Epicardial boundary could not be determined.")
    return myo, endocardium, epicardium


def solve_laplace_potential_2d(
    mask2d: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solves div(grad(phi)) = 0 inside LV myocardium (endo=0, epi=1)."""
    mask_arr = np.asarray(mask2d)
    if mask_arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask_arr.shape}")

    spacing_i, spacing_j = _inplane_spacing_mm(affine)
    myo, endocardium, epicardium = _laplace_boundaries(mask_arr)
    boundary = endocardium | epicardium
    interior = myo & ~boundary

    potential = np.full(mask_arr.shape, np.nan, dtype=np.float64)
    potential[endocardium] = 0.0
    potential[epicardium] = 1.0

    interior_ij = np.argwhere(interior)
    if len(interior_ij) == 0:
        return potential, {
            "status": "warn",
            "reason": "no_interior_laplace_unknowns",
            "unknown_count": 0,
            "endocardial_count": int(endocardium.sum()),
            "epicardial_count": int(epicardium.sum()),
        }

    index_map = np.full(mask_arr.shape, -1, dtype=np.int64)
    for row_index, (i, j) in enumerate(interior_ij):
        index_map[i, j] = row_index

    n_unknown = len(interior_ij)
    matrix = lil_matrix((n_unknown, n_unknown), dtype=np.float64)
    rhs = np.zeros(n_unknown, dtype=np.float64)

    weight_i = 1.0 / (spacing_i ** 2)
    weight_j = 1.0 / (spacing_j ** 2)
    neighbours = [(-1, 0, weight_i), (1, 0, weight_i), (0, -1, weight_j), (0, 1, weight_j)]
    ni, nj = mask_arr.shape

    for row_index, (i, j) in enumerate(interior_ij):
        diagonal = 0.0
        for di, dj, weight in neighbours:
            ii = int(i) + di
            jj = int(j) + dj
            if ii < 0 or ii >= ni or jj < 0 or jj >= nj:
                continue
            if not myo[ii, jj]:
                continue
            diagonal += weight
            if interior[ii, jj]:
                matrix[row_index, index_map[ii, jj]] -= weight
            elif endocardium[ii, jj]:
                pass
            elif epicardium[ii, jj]:
                rhs[row_index] += weight

        if diagonal <= 0.0:
            return potential, {
                "status": "fail",
                "reason": "isolated_laplace_unknown",
                "unknown_count": int(n_unknown),
            }
        matrix[row_index, row_index] = diagonal

    try:
        solution = spsolve(matrix.tocsr(), rhs)
    except Exception as exc:
        return potential, {
            "status": "fail",
            "reason": "laplace_linear_solver_failed",
            "message": str(exc),
            "unknown_count": int(n_unknown),
        }

    if not np.all(np.isfinite(solution)):
        return potential, {
            "status": "fail",
            "reason": "laplace_solution_non_finite",
            "unknown_count": int(n_unknown),
        }

    solution = np.clip(solution, 0.0, 1.0)
    potential[interior_ij[:, 0], interior_ij[:, 1]] = solution
    myo_values = potential[myo]
    return potential, {
        "status": "pass",
        "reason": None,
        "unknown_count": int(n_unknown),
        "endocardial_count": int(endocardium.sum()),
        "epicardial_count": int(epicardium.sum()),
        "potential_min": float(np.nanmin(myo_values)),
        "potential_max": float(np.nanmax(myo_values)),
        "spacing_i_mm": spacing_i,
        "spacing_j_mm": spacing_j,
    }


def _laplace_gradient_2d(
    potential: np.ndarray,
    myo: np.ndarray,
    spacing_i: float,
    spacing_j: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes physical gradient (per mm) of the Laplace potential inside myocardium."""
    grad_i = np.zeros_like(potential, dtype=np.float64)
    grad_j = np.zeros_like(potential, dtype=np.float64)
    ni, nj = potential.shape

    for i, j in np.argwhere(myo):
        has_minus_i = i > 0 and myo[i - 1, j]
        has_plus_i = i + 1 < ni and myo[i + 1, j]
        if has_minus_i and has_plus_i:
            grad_i[i, j] = (potential[i + 1, j] - potential[i - 1, j]) / (2.0 * spacing_i)
        elif has_plus_i:
            grad_i[i, j] = (potential[i + 1, j] - potential[i, j]) / spacing_i
        elif has_minus_i:
            grad_i[i, j] = (potential[i, j] - potential[i - 1, j]) / spacing_i

        has_minus_j = j > 0 and myo[i, j - 1]
        has_plus_j = j + 1 < nj and myo[i, j + 1]
        if has_minus_j and has_plus_j:
            grad_j[i, j] = (potential[i, j + 1] - potential[i, j - 1]) / (2.0 * spacing_j)
        elif has_plus_j:
            grad_j[i, j] = (potential[i, j + 1] - potential[i, j]) / spacing_j
        elif has_minus_j:
            grad_j[i, j] = (potential[i, j] - potential[i, j - 1]) / spacing_j

    nearest_indices = distance_transform_edt(~myo, return_distances=False, return_indices=True)
    return grad_i[tuple(nearest_indices)], grad_j[tuple(nearest_indices)]


def _sample_2d(array: np.ndarray, position_ij: np.ndarray) -> float:
    pos = np.asarray(position_ij, dtype=float)
    coords = np.array([[pos[0]], [pos[1]]])
    return float(map_coordinates(array, coords, order=1, mode="nearest")[0])


def _trace_laplace_streamline(
    seed_ij: np.ndarray,
    grad_i: np.ndarray,
    grad_j: np.ndarray,
    mask2d: np.ndarray,
    spacing_i: float,
    spacing_j: float,
    direction_sign: int,
    step_mm: float,
    max_length_mm: float,
) -> dict[str, Any]:
    """Traces one direction of a normalized Laplace gradient streamline using midpoint RK2."""
    if direction_sign not in (-1, 1):
        raise ValueError("direction_sign must be -1 or +1.")
    if step_mm <= 0:
        raise ValueError("step_mm must be positive.")

    position = np.asarray(seed_ij, dtype=float).copy()
    myo = mask2d == 2
    ni, nj = mask2d.shape
    length_mm = 0.0
    max_steps = int(np.ceil(max_length_mm / step_mm)) + 2

    for _ in range(max_steps):
        g_i = _sample_2d(grad_i, position)
        g_j = _sample_2d(grad_j, position)
        magnitude = float(np.hypot(g_i, g_j))
        if not np.isfinite(magnitude) or magnitude < 1e-10:
            return {
                "status": "fail",
                "length_mm": None,
                "exit_label": None,
                "reason": "gradient_too_small",
            }

        velocity = np.array(
            [
                direction_sign * g_i / magnitude / spacing_i,
                direction_sign * g_j / magnitude / spacing_j,
            ],
            dtype=float,
        )
        midpoint = position + 0.5 * step_mm * velocity
        mid_g_i = _sample_2d(grad_i, midpoint)
        mid_g_j = _sample_2d(grad_j, midpoint)
        mid_magnitude = float(np.hypot(mid_g_i, mid_g_j))
        if not np.isfinite(mid_magnitude) or mid_magnitude < 1e-10:
            return {
                "status": "fail",
                "length_mm": None,
                "exit_label": None,
                "reason": "midpoint_gradient_too_small",
            }

        midpoint_velocity = np.array(
            [
                direction_sign * mid_g_i / mid_magnitude / spacing_i,
                direction_sign * mid_g_j / mid_magnitude / spacing_j,
            ],
            dtype=float,
        )
        new_position = position + step_mm * midpoint_velocity

        nearest = np.rint(new_position).astype(int)
        ii, jj = int(nearest[0]), int(nearest[1])
        if ii < 0 or ii >= ni or jj < 0 or jj >= nj:
            return {
                "status": "fail",
                "length_mm": None,
                "exit_label": None,
                "reason": "streamline_left_fov",
            }

        if not myo[ii, jj]:
            return {
                "status": "pass",
                "length_mm": float(length_mm + step_mm),
                "exit_label": int(mask2d[ii, jj]),
                "reason": None,
            }

        position = new_position
        length_mm += step_mm
        if length_mm >= max_length_mm:
            return {
                "status": "fail",
                "length_mm": None,
                "exit_label": None,
                "reason": "streamline_max_length_exceeded",
            }

    return {
        "status": "fail",
        "length_mm": None,
        "exit_label": None,
        "reason": "streamline_max_steps_exceeded",
    }


def laplace_2d_thickness(
    mask: np.ndarray,
    affine: np.ndarray,
    references: list[SliceReference],
    step_mm: float = 0.1,
    max_length_mm: float = 50.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Computes 2D Laplace streamline LV myocardial thickness (mm) on ED-referenced slices."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape={mask.shape}")
    if step_mm <= 0.0:
        raise ValueError("step_mm must be positive.")
    if max_length_mm <= 0.0:
        raise ValueError("max_length_mm must be positive.")

    thickness = np.full(mask.shape, np.nan, dtype=np.float32)
    slice_info: list[dict[str, Any]] = []
    spacing_i, spacing_j = _inplane_spacing_mm(affine)

    def _empty_info(
        k: int,
        status: str,
        reason: str,
        *,
        lv_count: int = 0,
        myo_count: int = 0,
        rv_count: int = 0,
        solver: dict[str, Any] | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "slice": k,
            "status": status,
            "reason": reason,
            "lv_count": lv_count,
            "myo_count": myo_count,
            "rv_count": rv_count,
            "valid_sample_count": 0,
            "failed_sample_count": 0,
            "coverage_ratio": 0.0,
            "median_thickness_mm": None,
            "failure_reasons": {},
            "solver": solver,
        }
        if message is not None:
            info["message"] = message
        return info

    for ref in references:
        k = int(ref.k)
        if k < 0 or k >= mask.shape[2]:
            slice_info.append(_empty_info(k, "unavailable", "slice_out_of_bounds"))
            continue

        mask2d = mask[:, :, k]
        lv_count = int(np.sum(mask2d == 3))
        myo_count = int(np.sum(mask2d == 2))
        rv_count = int(np.sum(mask2d == 1))

        if lv_count == 0 and myo_count == 0:
            slice_info.append(
                _empty_info(k, "unavailable", "missing_lv_and_myo", lv_count=lv_count, myo_count=myo_count, rv_count=rv_count)
            )
            continue
        if lv_count == 0:
            slice_info.append(
                _empty_info(k, "unavailable", "missing_lv", lv_count=lv_count, myo_count=myo_count, rv_count=rv_count)
            )
            continue
        if myo_count == 0:
            slice_info.append(
                _empty_info(k, "unavailable", "missing_myo", lv_count=lv_count, myo_count=myo_count, rv_count=rv_count)
            )
            continue

        try:
            potential, solver_info = solve_laplace_potential_2d(mask2d=mask2d, affine=affine)
        except ValueError as exc:
            slice_info.append(
                _empty_info(
                    k, "fail", "invalid_laplace_domain",
                    lv_count=lv_count, myo_count=myo_count, rv_count=rv_count, message=str(exc),
                )
            )
            continue

        if solver_info["status"] != "pass":
            slice_info.append(
                _empty_info(
                    k,
                    "unavailable" if solver_info["status"] == "warn" else "fail",
                    solver_info.get("reason", "laplace_solver_failed"),
                    lv_count=lv_count,
                    myo_count=myo_count,
                    rv_count=rv_count,
                    solver=solver_info,
                )
            )
            continue

        try:
            myo, endocardium, _ = _laplace_boundaries(mask2d)
        except ValueError as exc:
            slice_info.append(
                _empty_info(
                    k, "fail", "invalid_laplace_boundaries",
                    lv_count=lv_count, myo_count=myo_count, rv_count=rv_count, solver=solver_info, message=str(exc),
                )
            )
            continue

        grad_i, grad_j = _laplace_gradient_2d(
            potential=potential, myo=myo, spacing_i=spacing_i, spacing_j=spacing_j
        )
        seeds = np.argwhere(endocardium)
        if len(seeds) == 0:
            slice_info.append(
                _empty_info(
                    k, "fail", "no_endocardial_samples",
                    lv_count=lv_count, myo_count=myo_count, rv_count=rv_count, solver=solver_info,
                )
            )
            continue

        valid_count = 0
        failed_count = 0
        failure_reasons: dict[str, int] = {}

        for seed in seeds:
            inward = _trace_laplace_streamline(
                seed_ij=seed, grad_i=grad_i, grad_j=grad_j, mask2d=mask2d,
                spacing_i=spacing_i, spacing_j=spacing_j, direction_sign=-1,
                step_mm=step_mm, max_length_mm=max_length_mm,
            )
            outward = _trace_laplace_streamline(
                seed_ij=seed, grad_i=grad_i, grad_j=grad_j, mask2d=mask2d,
                spacing_i=spacing_i, spacing_j=spacing_j, direction_sign=1,
                step_mm=step_mm, max_length_mm=max_length_mm,
            )
            valid = (
                inward["status"] == "pass"
                and outward["status"] == "pass"
                and inward["exit_label"] == 3
                and outward["exit_label"] in (0, 1)
            )
            if not valid:
                failed_count += 1
                in_reason = inward.get("reason") or f"exit_label_{inward.get('exit_label')}"
                out_reason = outward.get("reason") or f"exit_label_{outward.get('exit_label')}"
                reason = f"in={in_reason};out={out_reason}"
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                continue

            thickness[int(seed[0]), int(seed[1]), k] = (
                float(inward["length_mm"]) + float(outward["length_mm"])
            )
            valid_count += 1

        if valid_count == 0:
            status, reason = "fail", "no_valid_laplace_streamlines"
        elif failed_count > 0:
            status, reason = "warn", "some_laplace_streamlines_failed"
        else:
            status, reason = "pass", None

        valid_values = thickness[:, :, k]
        valid_values = valid_values[np.isfinite(valid_values)]
        slice_info.append(
            {
                "slice": k,
                "status": status,
                "reason": reason,
                "lv_count": lv_count,
                "myo_count": myo_count,
                "rv_count": rv_count,
                "valid_sample_count": int(valid_count),
                "failed_sample_count": int(failed_count),
                "coverage_ratio": float(valid_count / len(seeds)),
                "median_thickness_mm": float(np.median(valid_values)) if len(valid_values) > 0 else None,
                "failure_reasons": failure_reasons,
                "solver": solver_info,
            }
        )

    return thickness, slice_info


def nearest_boundary_thickness(
    mask: np.ndarray,
    affine: np.ndarray,
    references: list[SliceReference],
) -> np.ndarray:
    """Baseline thickness estimator: endocardial distance to nearest epicardial boundary (mm)."""
    output = np.full(mask.shape, np.nan, dtype=np.float32)
    for ref in references:
        k = ref.k
        sl = mask[:, :, k]
        lv = sl == 3
        myo = sl == 2
        if not lv.any() or not myo.any():
            continue

        myo_boundary = myo & ~binary_erosion(myo)
        endocardium = myo & binary_dilation(lv)
        epicardium = myo_boundary & ~endocardium

        endo_ij = np.argwhere(endocardium)
        epi_ij = np.argwhere(epicardium)
        if len(endo_ij) == 0 or len(epi_ij) == 0:
            continue

        endo_world = ij_to_world(endo_ij, k, affine)
        epi_world = ij_to_world(epi_ij, k, affine)
        distances, _ = cKDTree(epi_world).query(endo_world, k=1)
        output[endo_ij[:, 0], endo_ij[:, 1], k] = distances.astype(np.float32)
    return output
