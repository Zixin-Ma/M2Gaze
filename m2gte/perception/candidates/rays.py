"""Sample gaze cones and allocate angular rays using the Gaussian density."""

from functools import lru_cache
from time import perf_counter

import numpy as np

from m2gte.perception.candidates.coordinates import gaze_rotation


def unique_rays(rays):
    rays = np.asarray(rays, np.float64)
    _, first = np.unique(np.round(rays, 12), axis=0, return_index=True)
    return rays[np.sort(first)]


def validate_density(half_angle_deg, angular_step_deg, angles, weights):
    angles, weights = np.asarray(angles, float), np.asarray(weights, float)
    if not 0 < angular_step_deg <= half_angle_deg < 90:
        raise ValueError("Invalid angular ray resolution or cone angle")
    if (
        angles.ndim != 1
        or weights.ndim != 1
        or len(angles) != len(weights) + 1
        or not len(weights)
        or not np.isfinite(angles).all()
        or not np.isfinite(weights).all()
        or angles[0] != 0
        or angles[-1] != half_angle_deg
        or (np.diff(angles) <= 0).any()
        or (weights <= 0).any()
    ):
        raise ValueError(
            "Density bands must span the cone and have finite positive weights"
        )
    return angles, weights


def axis_density(
    theta_deg, function="gaussian", sigma_deg=10.0, amplitude=1.5, floor=0.5
):
    """Continuous density per unit solid angle; floor reserves outer exploration."""
    values = np.asarray(theta_deg, float)
    if (
        not np.isfinite([sigma_deg, amplitude, floor]).all()
        or sigma_deg <= 0
        or amplitude < 0
        or floor <= 0
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "Continuous density requires finite angles, positive sigma/floor, nonnegative amplitude"
        )
    if function == "gaussian":
        return floor + amplitude * np.exp(-0.5 * (values / sigma_deg) ** 2)
    if function == "cauchy":
        return floor + amplitude / (1 + (values / sigma_deg) ** 2)
    raise ValueError("Unknown continuous axis-density function")


@lru_cache(maxsize=64)
def density_profile(half_angle_deg, function, sigma_deg, amplitude, floor):
    if not 0 < half_angle_deg < 90:
        raise ValueError("Invalid cone angle")
    theta = np.linspace(0.0, np.deg2rad(half_angle_deg), 4097)
    weights = axis_density(np.rad2deg(theta), function, sigma_deg, amplitude, floor)

    def integrate(area):
        mass = np.r_[0.0, np.cumsum(0.5 * (weights[1:] + weights[:-1]) * np.diff(area))]
        return mass / mass[-1]

    area = np.tan(theta) ** 2
    profile = dict(
        theta_rad=theta,
        solid_angle_cdf=integrate(1 - np.cos(theta)),
        gnomonic_area=area,
        gnomonic_cdf=integrate(area),
    )
    for array in profile.values():
        array.setflags(write=False)
    return profile


def angular_representatives(
    index,
    origin,
    directions,
    step,
    half_angle_deg,
    near_m,
    far_m,
    angles,
    weights,
    axis_dense=False,
    density=None,
    gaze_weights=None,
    relative=None,
):
    if relative is None:
        relative = relative_geometry(index.points, origin, directions, gaze_weights)
    delta, distance, unit, rotation, axes, locals_ = relative
    forward = delta @ rotation[2] > 0
    pitch = np.tan(np.deg2rad(step))
    selected = []
    for axis, local in zip(axes, locals_):
        valid = forward & (local[:, 2] >= np.cos(np.deg2rad(half_angle_deg)) - 1e-12)
        valid &= (distance > near_m) & (distance <= far_m)
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        xy = local[rows, :2] / local[rows, 2, None]
        if axis_dense:
            radius = np.linalg.norm(xy, axis=1)
            if density is None:
                boundaries = np.tan(np.deg2rad(angles)) ** 2
                area = radius**2
                mass = np.zeros(len(rows))
                for lower, upper, weight in zip(
                    boundaries[:-1], boundaries[1:], weights
                ):
                    mass += weight * np.clip(area - lower, 0, upper - lower)
                total = np.dot(np.diff(boundaries), weights)
                warped = np.sqrt(boundaries[-1] * mass / total)
            else:
                mass = np.interp(
                    radius**2, density["gnomonic_area"], density["gnomonic_cdf"]
                )
                warped = np.sqrt(density["gnomonic_area"][-1] * mass)
            xy = xy * (warped / np.maximum(radius, 1e-12))[:, None]
        cells = np.floor(xy / pitch + 0.5).astype(np.int64)
        residual = np.sum((xy - cells * pitch) ** 2, axis=1)
        order = np.lexsort((rows, distance[rows], residual, cells[:, 1], cells[:, 0]))
        ordered = cells[order]
        first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
        selected.append(rows[order[first]])
    return np.unique(np.concatenate(selected)) if selected else np.empty(0, int)


def spherical_rays(directions, count, angles, weights, density=None, gaze_weights=None):
    weights = np.asarray(weights, float)
    _, axes = gaze_rotation(directions, gaze_weights=gaze_weights)
    if gaze_weights is None:
        axes = unique_rays(axes)
        quotas = np.array(
            [count // len(axes) + (j < count % len(axes)) for j in range(len(axes))]
        )
    else:
        # Merge duplicate direction masses before integer budget allocation.
        keys = np.round(axes, 12)
        _, first, inverse = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        mass = np.bincount(inverse, weights=np.asarray(gaze_weights, float))
        order = np.argsort(first)
        axes = axes[first[order]]
        mass = mass[order]
        mass /= mass.sum()
        raw = count * mass
        quotas = np.floor(raw).astype(int)
        quotas[np.argsort(-(raw - quotas), kind="stable")[: count - quotas.sum()]] += 1
    pieces = []
    boundaries = 1 - np.cos(np.deg2rad(angles))
    masses = np.diff(boundaries) * weights
    cumulative = np.r_[0.0, np.cumsum(masses)]
    for j, axis in enumerate(axes):
        n = int(quotas[j])
        if not n:
            continue
        if density is None:
            mass = (np.arange(n) + 0.5) / n * cumulative[-1]
            band = np.searchsorted(cumulative[1:], mass)
            area = boundaries[band] + (mass - cumulative[band]) / weights[band]
            theta = np.arccos(1 - area)
        else:
            theta = np.interp(
                (np.arange(n) + 0.5) / n,
                density["solid_angle_cdf"],
                density["theta_rad"],
            )
        phi = np.arange(n) * np.pi * (3 - np.sqrt(5))
        basis, _ = gaze_rotation(axis[None])
        pieces.append(
            np.cos(theta)[:, None] * axis
            + np.sin(theta)[:, None]
            * (np.cos(phi)[:, None] * basis[0] + np.sin(phi)[:, None] * basis[1])
        )
    return unique_rays(np.concatenate(pieces)) if pieces else np.empty((0, 3), float)


def axis_dense_rays(
    search,
    index,
    origin,
    directions,
    half_angle_deg=30.0,
    angular_step_deg=2.0,
    near_m=0.2,
    far_m=200.0,
    preserve_face_rays=True,
    axis_density_angles_deg=(0.0, 8.0, 16.0, 30.0),
    axis_density_weights=(2.0, 1.0, 0.5),
    axis_density_function="piecewise",
    axis_density_sigma_deg=10.0,
    axis_density_amplitude=1.5,
    axis_density_floor=0.5,
    gaze_weights=None,
    target_ray_budget=None,
):

    start = perf_counter()
    angles, weights = validate_density(
        half_angle_deg, angular_step_deg, axis_density_angles_deg, axis_density_weights
    )
    density = (
        None
        if axis_density_function == "piecewise"
        else density_profile(
            half_angle_deg,
            axis_density_function,
            axis_density_sigma_deg,
            axis_density_amplitude,
            axis_density_floor,
        )
    )
    if not 0 <= near_m < far_m:
        raise ValueError("Invalid ray distance bounds")
    if preserve_face_rays and "face" not in search:
        raise ValueError("Face-preserving ray proposals require the geometry face mask")
    relative = relative_geometry(index.points, origin, directions, gaze_weights)
    delta, distance, unit, rotation, axes, _ = relative
    eligible = (unit @ axes.T).max(1) >= np.cos(np.deg2rad(half_angle_deg)) - 1e-12
    eligible &= (distance > near_m) & (distance <= far_m) & (delta @ rotation[2] > 0)
    face = (
        np.asarray(search["face"], bool)[index.source_indices]
        if preserve_face_rays
        else np.zeros(len(unit), bool)
    )
    face_rows = np.flatnonzero(eligible & face)
    uniform = angular_representatives(
        index,
        origin,
        directions,
        angular_step_deg,
        half_angle_deg,
        near_m,
        far_m,
        angles,
        weights,
        gaze_weights=gaze_weights,
        relative=relative,
    )
    # Select once at the configured pitch. Surface coverage does not need to
    # match the uniform reference count; angular exploration fills the balance.
    representatives = angular_representatives(
        index,
        origin,
        directions,
        angular_step_deg,
        half_angle_deg,
        near_m,
        far_m,
        angles,
        weights,
        axis_dense=True,
        density=density,
        gaze_weights=gaze_weights,
        relative=relative,
    )
    reference = unique_rays(
        np.concatenate(
            [
                cone_rays(directions, half_angle_deg, angular_step_deg),
                unit[uniform],
                unit[face_rows],
            ]
        )
    )
    target = len(reference) if target_ray_budget is None else int(target_ray_budget)
    faces = unique_rays(unit[face_rows])
    if len(faces) >= target:
        if target_ray_budget is None:
            raise RuntimeError("No angular exploration budget after face preservation")
        coords = faces @ rotation.T
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        faces = faces[order[np.linspace(0, len(order) - 1, target - 1).astype(int)]]
        face_rows = np.empty(0, int)
    centers = unique_rays(np.concatenate([unit[representatives], faces]))
    before_cap = len(centers)
    # A warped grid can occasionally cover more occupied cells. Preserve all
    # face directions and reserve at least one angular ray without changing B.
    if len(centers) >= target:
        face_keys = {tuple(row) for row in np.round(faces, 12)}
        general = centers[
            [tuple(row) not in face_keys for row in np.round(centers, 12)]
        ]
        quota = target - 1 - len(faces)
        coords = general @ rotation.T
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        general = (
            general[order[np.linspace(0, len(order) - 1, quota).astype(int)]]
            if quota
            else general[:0]
        )
        centers = unique_rays(np.concatenate([faces, general]))
    needed = target - len(centers)
    if needed <= 0:
        raise RuntimeError("No angular exploration budget after face preservation")
    n = needed
    for _ in range(20):
        angular = spherical_rays(
            directions, n, angles, weights, density=density, gaze_weights=gaze_weights
        )
        merged = unique_rays(np.concatenate([centers, angular]))
        extra = merged[len(centers) :]
        if len(extra) >= needed:
            extra = extra[np.linspace(0, len(extra) - 1, needed).astype(int)]
            break
        n += needed - len(extra) + 1
    else:
        raise RuntimeError("Cannot match total ray budget")
    rays = np.concatenate([centers, extra])
    report = dict(
        ray_distribution="axis_dense",
        budget_reference_step_deg=angular_step_deg,
        surface_representative_step_deg=angular_step_deg,
        surface_selection_passes=1,
        uniform_surface_representatives=len(uniform),
        fixed_step_surface_representatives=len(representatives),
        surface_direction_cap_removed=before_cap - len(centers),
        reference_ray_budget=target,
        angular_rays=len(extra),
        supplemental_surface_rays=len(centers),
        preserved_face_center_rays=len(faces),
        preserve_face_rays=bool(preserve_face_rays),
        axis_density_angles_deg=angles.tolist(),
        axis_density_weights=weights.tolist(),
        proposal_seconds=perf_counter() - start,
        full_geometry_for_occlusion=True,
        target_score_used=False,
        density_method="weighted radial solid-angle CDF and warped gnomonic center bins; Fibonacci azimuths",
        axis_density_function=axis_density_function,
    )
    if density is not None:
        report.update(
            axis_density_sigma_deg=axis_density_sigma_deg,
            axis_density_amplitude=axis_density_amplitude,
            axis_density_floor=axis_density_floor,
        )
    if gaze_weights is not None:
        report["gaze_direction_weights"] = (
            np.asarray(gaze_weights, float) / np.sum(gaze_weights)
        ).tolist()
    return rays, report


def relative_geometry(points, origin, directions, gaze_weights=None):
    """Once per observer, shared by uniform and warped angular binning."""
    delta = points - np.asarray(origin, float)
    distance = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(distance[:, None], 1e-12)
    rotation, axes = gaze_rotation(directions, gaze_weights=gaze_weights)
    locals_ = [unit @ gaze_rotation(axis[None])[0].T for axis in axes]
    return delta, distance, unit, rotation, axes, locals_


def cone_rays(directions, half_angle_deg=30.0, angular_step_deg=1.5):
    if not 0 < angular_step_deg <= half_angle_deg < 90:
        raise ValueError("Invalid angular ray resolution or cone angle")
    _, axes = gaze_rotation(directions)
    rays = []
    angles = np.r_[
        np.arange(angular_step_deg, half_angle_deg, angular_step_deg), half_angle_deg
    ]
    for axis in axes:
        rotation, _ = gaze_rotation(axis[None])
        right, down = rotation[:2]
        rays.append(axis[None])
        for degrees in angles:
            angle = np.deg2rad(degrees)
            count = max(
                1,
                int(np.ceil(2 * np.pi * np.sin(angle) / np.deg2rad(angular_step_deg))),
            )
            phase = np.arange(count) * (2 * np.pi / count)
            rays.append(
                np.cos(angle) * axis
                + np.sin(angle)
                * (np.cos(phase)[:, None] * right + np.sin(phase)[:, None] * down)
            )
    rays = np.concatenate(rays)
    _, first = np.unique(np.round(rays, 12), axis=0, return_index=True)
    return rays[np.sort(first)]
