"""Assemble the static cabin, live faces and exterior depth grids for a frame."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from m2gte.perception.scene.surfaces.depth_grid import ExteriorDepthIndex
from m2gte.perception import camera as camera_model
from m2gte.perception.scene.depth import calibration, matching, refine
from m2gte.perception.scene.encode import scene_input
from m2gte.perception.scene.surfaces.face_depth import FaceDepthIndex
from m2gte.perception.scene.masks.policy import file_hash, read_mask, scene_views
from m2gte.perception.scene.surfaces.mesh import load_mesh_surface, static_observations
from m2gte.perception.data import (
    atomic_json,
    atomic_npz,
    load_npz,
    perception_root,
    stage_path,
)


def load_frame_observations(config, frame):
    """Read masked RGB, raw MoGe camera-Z, and the matching pixel calibration."""
    root = perception_root(config, "depth")
    images, cameras, depths, masks = {}, {}, {}, {}
    for view in scene_views(frame):
        path = stage_path(root, "depth", frame, view)
        stored = load_npz(path)
        if not bool(stored.get("input_masked_before_moge", False)):
            raise ValueError(f"{path}: expected MoGe depth from masked RGB")
        image, keep = scene_input(config, frame, view)
        depth = stored["depth"]
        if image.shape[:2] != depth.shape:
            raise ValueError(f"{path}: depth and RGB dimensions differ")
        np.testing.assert_array_equal(keep, stored["scene_keep_mask"])
        height, width = depth.shape
        images[view] = image
        cameras[view] = frame.cameras[view].resized(width, height)
        depths[view] = depth
        masks[view] = stored["mask"] & keep
    return images, cameras, depths, masks


@lru_cache(maxsize=3)
def static_context(file, sha256):
    folder = Path(file).parent
    cloud = load_npz(folder / "cloud.npz")
    observations = static_observations(
        {"cabin_warmup": {"cache": str(folder), "frames": [0]}}
    )
    return cloud, observations, load_mesh_surface(file, sha256)


def input_hash(images, cameras, depths, masks):
    digest = hashlib.sha256()
    for view, camera in cameras.items():
        for array in (images[view], camera.K, camera.T, depths[view], masks[view]):
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def corrected_depths(config, frame, images, cameras, depths, masks):
    """Apply SIFT scale to all views and a spatial correction to cabin views."""
    options = config["multiview_geometry"]
    if (
        not options.get("exterior_original_scale_only")
        or options.get("exterior_triangulation_scale")
        or options.get("exterior_guided_matches")
    ):
        raise ValueError("The full baseline uses scale-only exterior depth correction")

    inputs = input_hash(images, cameras, depths, masks)
    root = perception_root(config, "depth")
    code = {
        module.__name__: file_hash(module.__file__)
        for module in (camera_model, calibration, matching, refine)
    }
    identity = dict(inputs=inputs, options=options, code=code)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = Path(config["cache_root"]) / "depth_consistent" / digest[:16] / frame.key
    cached = folder / "report.json"
    if cached.is_file():
        report = json.loads(cached.read_text(encoding="utf-8"))
        if report["source_signature"] != digest:
            raise ValueError(f"{cached}: corrected depth cache identity differs")
        scales = report["scales"]
    else:
        warmup_scale = root / "calibration" / (frame.key + ".json")
        scales = (
            json.loads(warmup_scale.read_text(encoding="utf-8"))
            if warmup_scale.is_file()
            else calibration.calibrate_depths(images, cameras, depths, masks)
        )
        scaled = {view: depths[view] * scales[view]["scale"] for view in cameras}
        start = perf_counter()
        corrected, report, matches = refine.refine_depths(
            images, cameras, scaled, masks, options
        )
        for view in cameras:
            if view.startswith("V"):
                atomic_npz(
                    folder / "depths" / (view + ".npz"),
                    {"depth": corrected[view].astype(np.float32)},
                )
        report.update(
            source_signature=digest,
            scales=scales,
            depth_refinement_seconds=perf_counter() - start,
            correspondences=[
                dict(
                    a=m.a, b=m.b, ua=m.ua.tolist(), ub=m.ub.tolist(), xyz=m.xyz.tolist()
                )
                for m in matches
            ],
        )
        atomic_json(cached, report)

    corrected = {}
    for view in cameras:
        if view.startswith("V"):
            corrected[view] = load_npz(folder / "depths" / (view + ".npz"))["depth"]
        else:
            scaled = depths[view] * scales[view]["scale"]
            corrected[view] = np.where(masks[view], scaled, np.nan).astype(np.float32)
    return corrected


def build_frame_scene(config, frame, mesh, options):
    """Build geometry and appearance context shared by all tracks in a frame."""
    images, cameras, depths, masks = load_frame_observations(config, frame)
    depths = corrected_depths(config, frame, images, cameras, depths, masks)
    dino_root = perception_root(config, "dino")
    dino = {
        view: load_npz(stage_path(dino_root, "dino", frame, view)) for view in cameras
    }
    masks_root = Path(config["scene"]["window_mask_root"])
    face_masks = {}
    for view in cameras:
        if not view.startswith("V"):
            continue
        path = masks_root / frame.key / (view + "_faces.png")
        raw = read_mask(path).astype(np.uint8)
        height, width = depths[view].shape
        face_masks[view] = masks[view] & (
            cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        )

    cloud, observations, mesh_surface = static_context(mesh["file"], mesh["sha256"])
    context = dict(
        cloud=cloud,
        refiner=SimpleNamespace(
            static_observations=observations, face_masks=face_masks
        ),
        mesh=mesh_surface,
        cameras=cameras,
        depths=depths,
        masks=masks,
        dino=dino,
        exterior=ExteriorDepthIndex(
            cameras,
            depths,
            masks,
            edge_relative=options["depth_edge_relative"],
            edge_absolute=options["depth_edge_absolute_m"],
        ),
    )
    context["face_depth"] = FaceDepthIndex(context, options)
    return context
