"""Public API for the M2GTE core."""

from .geometry import gaze_rotation, to_vehicle
from .losses import m2gte_loss
from .model import CandidateTransformer

__all__ = ["CandidateTransformer", "gaze_rotation", "to_vehicle", "m2gte_loss"]
