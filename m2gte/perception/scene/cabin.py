"""Build the static cabin mesh from each capture's first synchronized frame."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from m2gte.perception.backbones import read_image
from m2gte.perception.camera import unit
from m2gte.perception.scene.depth import cabin_matching, matching, refine
from m2gte.perception.scene.depth.calibration import calibrate_depths
from m2gte.perception.scene.depth.matching import Correspondence, sample_depth
from m2gte.perception.scene.frame import load_frame_observations
from m2gte.perception.scene.masks.policy import (
    SCENE_VIEWS,
    file_hash,
    masked_scene_image,
)
from m2gte.perception.scene.surfaces.mesh import depth_mesh
from m2gte.perception.data import (
    atomic_json,
    atomic_npz,
    frames,
    load_npz,
    perception_root,
    stage_path,
)

VIEWS = ["V1", "V2", "V3", "V4"]


def _load_cabin_inputs(cfg, frame, depth_root, dino_root):
    calibration = depth_root / "calibration" / (frame.key + ".json")
    scales = json.loads(calibration.read_text())
    result = {}
    source_files = [calibration]
    for view in VIEWS:
        path = stage_path(depth_root, "depth", frame, view)
        dep = load_npz(path)
        if not bool(dep.get("input_masked_before_moge", False)):
            raise ValueError("Expected MoGe depth computed on the masked images")
        raw = dep["depth"]
        h, w = raw.shape
        c = frame.cameras[view].resized(w, h)
        rgb = read_image(frame.images[view], frame.cameras[view], cfg["max_side"])
        image, keep = masked_scene_image(cfg, frame, view, rgb)
        np.testing.assert_array_equal(keep, dep["scene_keep_mask"])
        mask = dep["mask"] & keep
        masks = []
        for folder, suffix in [
            (cfg["scene"]["window_mask_root"], "_faces"),
            (cfg["cabin_warmup"]["person_mask_root"], "_people"),
        ]:
            p = Path(folder) / frame.key / (view + suffix + ".png")
            a = cv2.imread(str(p), 0)
            if a is None:
                raise FileNotFoundError(p)
            masks.append(cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) > 0)
            source_files.append(p)
        dino_path = stage_path(dino_root, "dino", frame, view)
        result[view] = dict(
            camera=c,
            depth=(raw * scales[view]["scale"]).astype(np.float32),
            mask=mask,
            keep=keep,
            face=masks[0],
            people=masks[1],
            rgb=rgb,
            image=image,
            dino=load_npz(dino_path),
        )
        source_files.extend(
            [
                path,
                dino_path,
                frame.images[view],
                Path(cfg["scene"]["window_mask_root"]) / frame.key / (view + ".png"),
            ]
        )
    return result, source_files


def _refine_cabin_depth(data, anchors, options):
    masks = {v: s["mask"] & ~s["people"] & ~s["face"] for v, s in data.items()}
    anchors = [
        m
        for m in anchors
        if all(
            sample_depth(data[v]["depth"], masks[v], uv, check_edges=False)[1][0]
            for v, uv in [(m["a"], m["ua"]), (m["b"], m["ub"])]
        )
    ]
    matches = [
        Correspondence(
            m["a"],
            m["b"],
            np.array(m["ua"]),
            np.array(m["ub"]),
            np.array(m["xyz"]),
            m["error_px"],
        )
        for m in anchors
    ]
    cameras = {v: s["camera"] for v, s in data.items()}
    corrected, report, _ = refine.refine_depths(
        {v: s["image"] for v, s in data.items()},
        cameras,
        {v: s["depth"] for v, s in data.items()},
        masks,
        dict(
            min_view_matches=options["min_view_matches"],
            prior_weight=options["prior_weight"],
        ),
        matches=matches,
        max_depth_ratio=8.0,
        max_iterations=160,
    )
    for view, s in data.items():
        uv = np.array(
            [m.ua if view == m.a else m.ub for m in matches if view in (m.a, m.b)]
        )
        if report["views"][view]["status"] == "refined" and len(uv):
            h, w = s["depth"].shape
            yy, xx = np.mgrid[:h, :w]
            support = (
                cKDTree(uv).query(np.c_[xx.ravel(), yy.ravel()])[0].reshape(h, w)
                <= options["max_anchor_distance_px"]
            )
            s["depth"] = np.where(support, corrected[view], s["depth"]).astype(
                np.float32
            )
            report["views"][view]["applied_static_pixels"] = int(
                (support & masks[view]).sum()
            )
        else:
            report["views"][view]["applied_static_pixels"] = 0
    report.update(
        final_local_after=refine.correspondence_metrics(
            matches, cameras, {v: s["depth"] for v, s in data.items()}, masks
        ),
        accepted_static_anchors=len(matches),
        max_anchor_distance_px=options["max_anchor_distance_px"],
        initial_depth="scaled MoGe depth",
    )
    return report


def _freeze_cabin_mesh(data, folder, cfg):
    vertices = []
    faces = []
    view_ids = []
    offset = 0
    for view, s in data.items():
        c = s["camera"]
        mask = s["mask"] & ~s["people"] & ~s["face"]
        depth = np.where(mask, s["depth"], np.nan)
        mesh = depth_mesh(
            c,
            depth,
            mask,
            stride=cfg["cabin_warmup"]["mesh_stride"],
            edge_ratio=cfg["cabin_warmup"]["mesh_edge_ratio"],
            far=8.0,
        )
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
        view_ids.append(np.full(len(mesh.faces), SCENE_VIEWS.index(view), np.uint8))
        dino = s["dino"]
        h, w = mask.shape
        uv = np.rint(dino["uv"]).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        retained = np.zeros(len(uv), bool)
        retained[inside] = mask[uv[inside, 1], uv[inside, 0]]
        # Geometry and warm-up semantic visibility must share the new depth.
        atomic_npz(
            folder / "sources/0/observations" / (view + ".npz"),
            dict(
                depth=depth,
                mask=mask,
                K=c.K,
                T=c.T,
                dino_uv=dino["uv"][retained],
                dino_features=dino["features"][retained].astype(np.float16),
            ),
        )
    xyz = np.concatenate(vertices)
    triangles = np.concatenate(faces)
    if not len(triangles):
        raise ValueError("No valid static cabin triangles from the warm-up frame")
    corners = xyz[triangles].astype(np.float64)
    payload = dict(
        vertices=xyz,
        faces=triangles,
        normals=unit(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        ),
        source_view=np.concatenate(view_ids),
        source_frame=np.zeros(len(triangles), np.uint16),
    )
    atomic_npz(folder / "interior_mesh.npz", payload)
    # One metadata row per source view links a hit to its warm-up observation.
    views = np.unique(payload["source_view"])
    ids = np.array([np.flatnonzero(payload["source_view"] == v)[0] for v in views])
    n = len(ids)
    original = dict(
        points=corners[ids].mean(1).astype(np.float32),
        normals=payload["normals"][ids].astype(np.float32),
        normal_valid=np.ones(n, bool),
        radius=np.zeros(n, np.float32),
        face=np.zeros(n, bool),
        cabin=np.ones(n, bool),
        source_view=views,
        source_frame=np.zeros(n, np.uint16),
        geometry_layer=np.ones(n, np.uint8),
    )
    keys = [
        "points",
        "normals",
        "normal_valid",
        "radius",
        "face",
        "cabin",
        "source_view",
        "source_frame",
        "geometry_layer",
    ]
    atomic_npz(folder / "cloud.npz", {k: original[k] for k in keys})
    return dict(vertices=len(xyz), triangles=len(triangles))


def prepare_static_cabin(cfg):
    """Build one fixed cabin mesh from the first synchronized frame of each capture."""
    warm = cfg["cabin_warmup"]
    options = warm["static_rgb_constraints"]
    depth_root = perception_root(cfg, "depth")
    dino_root = perception_root(cfg, "dino")
    selected = list(frames(dict(cfg, frame_keys=warm["frame_keys"])))
    if {f.key for f in selected} != set(warm["frame_keys"]):
        raise ValueError("Warm-up source frames missing")
    for frame in selected:
        scale_path = depth_root / "calibration" / (frame.key + ".json")
        if not scale_path.is_file():
            observations = load_frame_observations(cfg, frame)
            atomic_json(scale_path, calibrate_depths(*observations))

    model = None
    metadata = {}
    code = {
        Path(file).name: file_hash(file)
        for file in (
            __file__,
            cabin_matching.__file__,
            matching.__file__,
            refine.__file__,
        )
    }
    for frame in selected:
        session = frame.key.rsplit("/", 1)[0]
        data, source_files = _load_cabin_inputs(cfg, frame, depth_root, dino_root)
        source = dict(
            options=options,
            planes_m=cabin_matching.PLANES,
            frame=frame.key,
            code=code,
            files={str(p): file_hash(p) for p in source_files},
            weights_sha256=file_hash(options["weights"]),
            cameras={
                v: dict(K=s["camera"].K.tolist(), T=s["camera"].T.tolist())
                for v, s in data.items()
            },
            mesh_stride=warm["mesh_stride"],
            mesh_edge_ratio=warm["mesh_edge_ratio"],
        )
        signature = hashlib.sha256(
            json.dumps(source, sort_keys=True).encode()
        ).hexdigest()
        folder = Path(warm["static_geometry_cache"]) / signature[:16] / session
        marker = folder / "report.json"
        if not marker.is_file():
            start = perf_counter()
            matching_start = perf_counter()
            if model is None:
                model = cabin_matching.matcher(options)
            anchors, pairs = cabin_matching.collect(model, data)
            matching_seconds = perf_counter() - matching_start
            solve_start = perf_counter()
            refinement = _refine_cabin_depth(data, anchors, options)
            solve_seconds = perf_counter() - solve_start
            mesh_start = perf_counter()
            geometry = _freeze_cabin_mesh(data, folder, cfg)
            mesh_seconds = perf_counter() - mesh_start
            atomic_json(
                folder / "anchors.json",
                dict(
                    anchors=anchors, pairs=pairs, GT_used=False, poses_optimized=False
                ),
            )
            report = dict(
                signature=signature,
                source=source,
                warmup_frame=frame.key,
                session=session,
                **geometry,
                refinement=refinement,
                matching_seconds=matching_seconds,
                solve_seconds=solve_seconds,
                mesh_write_seconds=mesh_seconds,
                seconds=perf_counter() - start,
                GT_used=False,
                poses_optimized=False,
                frozen=True,
                metadata_cloud_only=True
            )
            atomic_json(marker, report)
        else:
            report = json.loads(marker.read_text())
        if report["signature"] != signature:
            raise ValueError("Warm-up signature mismatch")
        path = folder / "interior_mesh.npz"
        metadata[session] = dict(
            file=str(path.resolve()),
            sha256=file_hash(path),
            triangles=report["triangles"],
        )
        print(
            session,
            metadata[session]["triangles"],
            metadata[session]["sha256"],
            flush=True,
        )
    if model is not None:
        del model
        torch.cuda.empty_cache()
    return metadata
