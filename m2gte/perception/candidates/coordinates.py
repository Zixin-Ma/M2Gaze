"""Filter geometry and construct gaze-local inputs for the selector."""

import numpy as np


def gaze_rotation(directions, gaze_weights=None):
    """Return the right, down and forward axes and normalized gaze directions."""
    directions = np.asarray(directions, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3 or not len(directions):
        raise ValueError("At least one RGB-predicted direction is required")
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(directions).all() or (norms < 1e-8).any():
        raise ValueError("Invalid gaze directions")
    directions = directions / norms[:, None]
    weights = np.ones(len(directions))
    if gaze_weights is not None:
        weights = np.asarray(gaze_weights, np.float64)
        if (
            weights.shape != (len(directions),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("Invalid gaze direction weights")
    forward = (directions * weights[:, None]).sum(0)
    if np.linalg.norm(forward) < 1e-6:
        forward = directions[weights.argmax()]
    forward /= np.linalg.norm(forward)
    reference_up = np.array([0.0, 0.0, 1.0])
    if abs(forward @ reference_up) > 0.99:
        reference_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, reference_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    # Right-handed convention: +X right, +Y down, +Z forward.
    return np.stack([right, down, forward]), directions


def canonical_geometry_indices(
    points, origin, directions, half_angle_deg=20.0, dedup_m=0.001, gaze_weights=None
):
    """Filter once, using the exact float32 XYZ that the network will receive."""
    points = np.asarray(points, dtype=np.float32).astype(np.float64)
    rotation, axes = gaze_rotation(directions, gaze_weights=gaze_weights)
    relative = points - np.asarray(origin, np.float64)
    distance = np.linalg.norm(relative, axis=1)
    unit = relative / np.maximum(distance[:, None], 1e-8)
    keep = np.isfinite(points).all(1) & (distance > 1e-4) & (relative @ rotation[2] > 0)
    keep &= (unit @ axes.T).max(1) >= np.cos(np.deg2rad(half_angle_deg)) - 1e-7
    indices = np.flatnonzero(keep)
    if len(indices):
        cells = np.floor(points[indices] / dedup_m).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        indices = indices[np.sort(first)]
    return indices


def pack_candidates(candidates, gaze):
    """Rotate verified first hits into the predicted-eye frame for the selector."""
    points = np.asarray(candidates["points"], dtype=np.float32)
    features = np.asarray(candidates["features"], dtype=np.float16)
    origin = np.asarray(gaze["origin"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or features.shape != (len(points), 384):
        raise ValueError("Expected [N, 3] points and [N, 384] descriptors")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite eye origin")

    rotation, _ = gaze_rotation(gaze["directions"], gaze.get("gaze_weights"))
    offsets = points.astype(np.float64) - origin
    local = offsets @ rotation.T
    if not np.isfinite(local).all() or not np.isfinite(features).all():
        raise ValueError("Candidate geometry and descriptors must be finite")
    if (local[:, 2] <= 0).any() or (np.sum(offsets * offsets, axis=1) <= 1e-8).any():
        raise ValueError("Candidates must be in front of the eye")

    return dict(
        points=local.astype(np.float32),
        features=features,
        origin=origin,
        rotation=rotation,
        semantic_valid=candidates["semantic_valid"],
        semantic_support=candidates["semantic_support"],
    )
