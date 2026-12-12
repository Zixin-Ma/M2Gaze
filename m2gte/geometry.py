"""Coordinate transforms between the vehicle and predicted-eye frames."""

import torch


def gaze_rotation(directions):
    """Return the vehicle-to-eye rotation for one occupant's [V, 3] view rays."""
    if directions.ndim != 2 or directions.shape[-1] != 3:
        raise ValueError("Gaze directions must have shape [V, 3]")
    directions = directions.to(dtype=torch.float64)
    norms = directions.norm(dim=-1, keepdim=True)
    if (
        len(directions) == 0
        or not torch.isfinite(directions).all()
        or (norms < 1e-8).any()
    ):
        raise ValueError("At least one finite, nonzero gaze direction is required")
    axes = directions / norms
    forward = axes.sum(dim=0)
    if forward.norm() < 1e-6:
        forward = axes[0]
    forward = forward / forward.norm()
    up = directions.new_tensor([0.0, 0.0, 1.0])
    if (forward @ up).abs() > 0.99:
        up = directions.new_tensor([0.0, 1.0, 0.0])
    right = torch.linalg.cross(forward, up)
    right = right / right.norm()
    down = torch.linalg.cross(forward, right)
    return torch.stack((right, down, forward))


def to_vehicle(point_local, eye_origin, rotation):
    """Restore selected points shaped [..., 3] with matching eye poses."""
    return (
        torch.einsum("...i,...ij->...j", point_local.to(rotation), rotation)
        + eye_origin
    )
