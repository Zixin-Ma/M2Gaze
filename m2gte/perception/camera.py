"""Pinhole cameras, coordinate transforms and calibrated triangulation."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

UE_TO_RIG = np.diag([1.0, -1.0, 1.0])


def unit(x, eps=1e-9):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def transform(T, p):
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def rigid_inverse(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -out[:3, :3] @ T[:3, 3]
    return out


@dataclass
class Camera:
    name: str
    K: np.ndarray
    T: np.ndarray
    width: int
    height: int
    dist: np.ndarray | None = None

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=np.float64)
        self.T = np.asarray(self.T, dtype=np.float64)
        self.dist = (
            np.zeros(5)
            if self.dist is None
            else np.asarray(self.dist, dtype=np.float64).ravel()
        )
        R = self.T[:3, :3]
        if not (
            np.isfinite(self.T).all()
            and np.allclose(R @ R.T, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(R), 1, atol=1e-5)
        ):
            raise ValueError(
                f"{self.name}: internal camera transform must be right-handed SE(3)"
            )
        if self.K.shape != (3, 3) or self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid intrinsics/image dimensions")

    @property
    def center(self):
        return rigid_inverse(self.T)[:3, 3]

    def undistort_uv(self, uv):
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, self.dist, P=self.K).reshape(-1, 2)

    def project(self, xyz, distorted=False):
        p = transform(self.T, xyz)
        q = p @ self.K.T
        uv = q[..., :2] / np.where(np.abs(q[..., 2:]) > 1e-9, q[..., 2:], 1e-9)
        if distorted:
            uv = cv2.projectPoints(
                np.asarray(p).reshape(-1, 3),
                np.zeros(3),
                np.zeros(3),
                self.K,
                self.dist,
            )[0].reshape(-1, 2)
        return uv, p[..., 2]

    def backproject(self, uv, depth):
        rays = (
            np.c_[
                np.asarray(uv).reshape(-1, 2),
                np.ones(np.asarray(uv).reshape(-1, 2).shape[0]),
            ]
            @ np.linalg.inv(self.K).T
        )
        return transform(rigid_inverse(self.T), rays * np.asarray(depth).reshape(-1, 1))

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        A = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        return Camera(
            self.name, A @ self.K, self.T.copy(), width, height, self.dist.copy()
        )


def triangulate(cameras, pixels, max_error=4.0, min_angle_deg=1.0):
    """Pair-hypothesis robust triangulation; returns None for unobservable rays.

    Pixels are UNDISTORTED. Reject cheirality, tiny baseline angle and outliers.
    """
    if len(cameras) < 2:
        return None
    pixels = np.asarray(pixels, dtype=np.float64)

    def solve(indices):
        A = []
        for i in indices:
            P = cameras[i].K @ cameras[i].T[:3]
            u, v = pixels[i]
            A.extend([u * P[2] - P[0], v * P[2] - P[1]])
        _, _, V = np.linalg.svd(np.stack(A))
        if abs(V[-1, 3]) < 1e-10:
            return None
        return V[-1, :3] / V[-1, 3]

    best = None
    for pair in combinations(range(len(cameras)), 2):
        p = solve(pair)
        if p is None:
            continue
        rays = [unit(p - cameras[i].center) for i in pair]
        angle = np.degrees(np.arccos(np.clip(np.dot(*rays), -1, 1)))
        if angle < min_angle_deg:
            continue
        errors = []
        for c, uv in zip(cameras, pixels):
            q, z = c.project(p[None])
            errors.append(np.linalg.norm(q[0] - uv) if z[0] > 0 else np.inf)
        inside = np.flatnonzero(np.asarray(errors) < max_error)
        rank = (
            len(inside),
            -float(np.mean(np.asarray(errors)[inside])) if len(inside) else -np.inf,
        )
        if len(inside) >= 2 and (best is None or rank > best[0]):
            best = (rank, inside)
    if best is None:
        return None
    p = solve(best[1])
    errors = [
        np.linalg.norm(cameras[i].project(p[None])[0][0] - pixels[i]) for i in best[1]
    ]
    return {"point": p, "inliers": best[1], "error_px": float(np.mean(errors))}


def unigaze_direction(pitchyaw, R_normalized_from_camera):
    pitch, yaw = pitchyaw
    label = np.array(
        [np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)]
    )
    # UniGaze predicts target-to-eye label convention; physical ray is eye-to-target.
    return unit(-R_normalized_from_camera.T @ label)
