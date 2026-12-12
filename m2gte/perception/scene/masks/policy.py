"""Apply capture-specific window and foreground masks to the cabin RGB views."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

EXTERIOR = ("F", "FL", "FR", "B", "BL", "BR")

CABIN = ("V1", "V2", "V3", "V4")

SCENE_VIEWS = EXTERIOR + CABIN

_FROZEN_MASKS = {}

_FROZEN_ROOTS = []

_ACTIVE_FROZEN_REFERENCE = None


@lru_cache(maxsize=131072)
def _stamped_hash(path, size, mtime_ns):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_hash(path):
    path = Path(path)
    stat = path.stat()
    return _stamped_hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def polygon_mask(polygons, width, height, reference_size):
    """Deterministic rasterization across the separate MoGe/gaze OpenCV runtimes."""
    rw, rh = reference_size
    y, x = np.meshgrid(
        (np.arange(height) + 0.5) * rh / height,
        (np.arange(width) + 0.5) * rw / width,
        indexing="ij",
    )
    result = np.zeros((height, width), bool)
    for points in polygons:
        inside = np.zeros_like(result)
        polygon = np.asarray(points, dtype=float)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            if a[1] == b[1]:
                continue
            crossing = (a[1] > y) != (b[1] > y)
            boundary_x = (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
            inside ^= crossing & (x < boundary_x)
        result |= inside
    return result


def scene_views(frame):
    """Check that the frame contains the calibrated cabin and exterior cameras."""
    missing = set(SCENE_VIEWS) - frame.cameras.keys()
    if missing:
        raise ValueError(f"Missing scene cameras: {sorted(missing)}")
    return SCENE_VIEWS


def policy_signature(config):
    global _ACTIVE_FROZEN_REFERENCE
    reference = config.get("frozen_scene_policy")
    if reference:
        payload = _frozen_policy(reference["file"], reference["sha256"])
        if payload["scene_definition"] != config["scene"]:
            raise ValueError("Frozen scene definition changed")
        policy = payload["policy"]
        if file_hash(policy["window_polygons"]) != policy["polygon_sha256"]:
            raise ValueError("Frozen camera aperture specification changed")
        identity = (reference["file"], reference["sha256"])
        if identity != _ACTIVE_FROZEN_REFERENCE:
            for name in ("window_mask_root", "foreground_keep_root"):
                if policy.get(name):
                    root = Path(policy[name]).resolve()
                    if root not in _FROZEN_ROOTS:
                        _FROZEN_ROOTS.append(root)
                    # The index stores paths relative to each mask directory.
                    _FROZEN_MASKS.update(
                        {
                            str((root / relative).resolve()): digest
                            for relative, digest in policy[name + "_content"]
                        }
                    )
            _ACTIVE_FROZEN_REFERENCE = identity
        return policy
    return _index_masks(config["scene"])


@lru_cache(maxsize=8)
def _frozen_policy(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Frozen scene policy index changed")
    return json.loads(data)


def _index_masks(scene):
    """Index the exact masks used by the depth and appearance encoders."""
    policy = dict(scene)
    policy["scene_views"] = list(SCENE_VIEWS)
    path = Path(policy["window_polygons"])
    policy["polygon_sha256"] = file_hash(path)
    for key in ("window_mask_root", "foreground_keep_root"):
        if policy.get(key):
            root = Path(policy[key])
            if not root.is_dir():
                raise FileNotFoundError(root)
            policy[key + "_content"] = [
                (p.relative_to(root).as_posix(), file_hash(p))
                for p in sorted(root.rglob("*.png"))
            ]
    return policy


def _file_mask(root, frame, view, camera):
    paths = [Path(root) / frame.key / (view + ".png"), Path(root) / (view + ".png")]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Required mask missing: {paths[0]} (or {paths[1]})")
    mask = read_mask(path)
    if mask.shape != (camera.height, camera.width):
        raise ValueError(f"{path}: mask must have native image dimensions")
    return mask


def read_mask(path):
    """Read a binary mask and verify its identity when it belongs to the frozen scene."""
    resolved = path.resolve()
    if any(resolved.is_relative_to(root) for root in _FROZEN_ROOTS):
        expected = _FROZEN_MASKS.get(str(resolved))
        if expected is None or file_hash(resolved) != expected:
            raise ValueError(f"Frozen mask content changed: {path}")
    mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot decode mask {path}")
    return mask > 0


def scene_keep_mask(config, frame, view, shape):
    """Masks are in native RGB pixels, then undistorted/resized with nearest sampling.

    Window masks: white=exclude. Optional foreground masks: white=retain the
    opaque person/object in front of an aperture. They must come from RGB only.
    Actual per-frame window masks are mandatory: a polygon-only fallback would
    incorrectly erase people and seats occluding the window.
    """
    if view not in SCENE_VIEWS:
        raise ValueError(f"Unknown scene camera {view}")
    h, w = shape
    if view in EXTERIOR:
        return np.ones((h, w), bool)
    camera = frame.cameras[view]
    policy = config["scene"]
    spec = json.loads(Path(policy["window_polygons"]).read_text(encoding="utf-8"))
    expected = spec["camera_sha256"][view]
    payload = dict(
        K=camera.K.tolist(),
        T=camera.T.tolist(),
        width=camera.width,
        height=camera.height,
    )
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{view}: fixed aperture calibration changed; supply a new mask specification"
        )
    if policy.get("window_mask_root"):
        excluded = _file_mask(policy["window_mask_root"], frame, view, camera)
    else:
        raise ValueError(
            "Prepare foreground-aware window masks before running the scene encoders."
        )
    if policy.get("foreground_keep_root"):
        excluded &= ~_file_mask(policy["foreground_keep_root"], frame, view, camera)
    if np.any(camera.dist):
        mx, my = cv2.initUndistortRectifyMap(
            camera.K,
            camera.dist,
            None,
            camera.K,
            (camera.width, camera.height),
            cv2.CV_32FC1,
        )
        excluded = cv2.remap(
            excluded.astype(np.uint8),
            mx,
            my,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=1,
        ).astype(bool)
    excluded = cv2.resize(
        excluded.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    radius = int(policy.get("mask_margin_px", 2))
    if radius < 0:
        raise ValueError("mask_margin_px must be nonnegative")
    if radius:
        excluded = cv2.dilate(
            excluded, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        )
    return excluded == 0


def masked_scene_image(config, frame, view, image):
    keep = scene_keep_mask(config, frame, view, image.shape[:2])
    masked = image.copy()
    masked[~keep] = config["scene"].get("mask_fill_bgr", [0, 0, 0])
    return masked, keep
