"""Cast and verify nearest surface hits, then attach their appearance."""

from time import perf_counter

import numpy as np

from m2gte.perception.scene.surfaces.face_depth import FaceDepthIndex, FaceMeshIndex
from m2gte.perception.scene.masks.policy import SCENE_VIEWS
from m2gte.perception.scene.surfaces.mesh import StaticMeshIndex
from m2gte.perception.candidates.budget import select_candidates
from m2gte.perception.candidates.coordinates import canonical_geometry_indices
from m2gte.perception.candidates.proposals import generate_rays
from m2gte.perception.candidates.semantics import ProjectedSemantics, camera_front_fov


def build_index(scene):
    return StaticMeshIndex(scene["cloud"], scene["mesh"])


def validate_exterior(points, source_view, scene):
    """Check exterior hits against supported, conflicting, and occluded depths."""
    n = len(points)
    support = np.zeros(n, np.uint16)
    conflicts = np.zeros(n, np.uint16)
    occluded = np.zeros(n, np.uint16)
    for v, camera in scene["cameras"].items():
        if v.startswith("V"):
            continue
        j = SCENE_VIEWS.index(v)
        uv, z, in_fov = camera_front_fov(camera, points)
        observed, safe = scene["exterior"].views[v].sample(uv)
        safe &= in_fov
        tol = np.maximum(0.08, 0.01 * z)
        support[safe & (abs(observed - z) < tol)] |= np.uint16(1 << j)
        conflicts[safe & (observed - z >= tol)] |= np.uint16(1 << j)
        occluded[safe & (z - observed >= tol)] |= np.uint16(1 << j)
    # Preserve source provenance separately; check the source against the same
    # triangle surface, without exempting it from conflict filtering.
    source_bits = (1 << source_view.astype(np.uint16)).astype(np.uint16)
    return support, conflicts, occluded, source_bits


def hybrid_query(scene, index, origin, rays, options, block_skip=None):
    skip = options["depth_block_skip"] if block_skip is None else block_skip
    if "face_depth" not in scene:
        scene["face_depth"] = FaceDepthIndex(scene, options)
    indoor = FaceMeshIndex(index, scene["face_depth"], skip).query(
        origin, rays, options["near_m"], options["far_m"]
    )
    exterior = scene["exterior"].query(
        origin,
        rays,
        options["near_m"],
        options["far_m"],
        indoor["distance"],
        skip,
    )
    outside = exterior["distance"] < indoor["distance"]
    distance = np.minimum(indoor["distance"], exterior["distance"])
    good = np.isfinite(distance)
    source = indoor["surface_indices"]
    proxy = np.maximum(source, 0)
    cloud = scene["cloud"]
    result = {
        k: cloud[k][proxy].copy()
        for k in [
            "normals",
            "normal_valid",
            "radius",
            "face",
            "cabin",
            "source_view",
            "source_frame",
            "geometry_layer",
        ]
    }
    result.update(
        distance=distance,
        points=np.full((len(rays), 3), np.nan),
        directions=rays.copy(),
        mesh_triangle_index=indoor["mesh_triangle_index"],
        surface_indices=source.copy(),
        pixel_triangle=exterior["pixel_triangle"],
    )
    result["points"][good] = origin + distance[good, None] * rays[good]
    result["normals"][outside] = exterior["normals"][outside]
    result["normal_valid"][outside] = True
    for k, val in [
        ("face", False),
        ("cabin", False),
        ("geometry_layer", 0),
        ("source_frame", 65535),
        ("radius", 0.0),
    ]:
        result[k][outside] = val
    result["source_view"][outside] = exterior["source_view"][outside]
    result["surface_indices"][outside] = -1
    result["mesh_triangle_index"][outside] = -1
    mesh_rows = np.flatnonzero((~outside) & (result["mesh_triangle_index"] >= 0))
    ids = result["mesh_triangle_index"][mesh_rows]
    mesh = index.static_mesh.data
    for key in ["normals", "source_view", "source_frame"]:
        result[key][mesh_rows] = mesh[key][ids]
    result["geometry_layer"][mesh_rows] = 1
    result["face"][mesh_rows] = False
    face = indoor["face_hit"]
    face_rows = indoor["use_face"] & good & (face["distance"] == distance)
    for key, value in [
        ("face", True),
        ("cabin", True),
        ("geometry_layer", 2),
        ("source_frame", 65535),
        ("radius", 0.0),
        ("normal_valid", True),
        ("surface_indices", -1),
        ("mesh_triangle_index", -1),
    ]:
        result[key][face_rows] = value
    result["normals"][face_rows] = face["normals"][face_rows]
    result["source_view"][face_rows] = face["source_view"][face_rows]
    result["face_pixel_triangle"] = np.where(face_rows, face["pixel_triangle"], -1)
    result.update(
        geometry_support=np.zeros(len(rays), np.uint16),
        geometry_conflicts=np.zeros(len(rays), np.uint16),
        geometry_occluded_views=np.zeros(len(rays), np.uint16),
        geometry_source_support=np.zeros(len(rays), np.uint16),
    )
    rows = np.flatnonzero(outside & good)
    if len(rows):
        evidence = validate_exterior(
            result["points"][rows], result["source_view"][rows], scene
        )
        for key, val in zip(
            [
                "geometry_support",
                "geometry_conflicts",
                "geometry_occluded_views",
                "geometry_source_support",
            ],
            evidence,
        ):
            result[key][rows] = val
    count = np.array(
        [
            int(v).bit_count()
            for v in result["geometry_support"] | result["geometry_source_support"]
        ],
        np.uint8,
    )
    result["geometry_support_count"] = count
    # A contradictory closest hit blocks this ray. Never jump through it to a
    # farther surface. Single-view observations remain explicitly low support.
    accepted = good & (
        (~outside)
        | ((count >= options["min_view_support"]) & (result["geometry_conflicts"] == 0))
    )
    result["accepted"] = accepted
    result["report"] = dict(
        indoor=indoor["report"],
        exterior=exterior["report"],
        raw_hits=int(good.sum()),
        accepted=int(accepted.sum()),
        multiview_exterior=int((outside & (count > 1)).sum()),
        conflicting_exterior=int((outside & (result["geometry_conflicts"] != 0)).sum()),
    )
    return result


def candidates(
    scene,
    gaze,
    options,
    half_angle_deg=20.0,
    dedup_m=0.001,
    index=None,
    rays=None,
):
    """Sample rays, filter nearest hits and attach visible-view descriptors."""
    if not 1 <= options["min_view_support"] <= 6 or dedup_m <= 0:
        raise ValueError("Invalid view support or deduplication distance")
    start = perf_counter()
    index = build_index(scene) if index is None else index
    rays, ray_report = (
        generate_rays(scene, gaze, options, half_angle_deg)
        if rays is None
        else (rays, dict(total_rays=len(rays)))
    )
    hits = hybrid_query(scene, index, np.asarray(gaze["origin"]), rays, options)
    keep = np.flatnonzero(hits["accepted"])
    if len(keep):
        keep = keep[
            canonical_geometry_indices(
                hits["points"][keep],
                gaze["origin"],
                gaze["directions"],
                half_angle_deg,
                dedup_m,
                gaze.get("gaze_weights"),
            )
        ]
    budget_report = None
    if len(keep):
        selected, budget_report = select_candidates(
            hits["points"][keep],
            hits["face"][keep],
            hits["geometry_layer"][keep],
            gaze["origin"],
            gaze["directions"],
            options["candidate_budget"],
            half_angle_deg=half_angle_deg,
        )
        keep = keep[selected]
    report = dict(
        half_angle_deg=half_angle_deg,
        ray_sampling=ray_report,
        first_hit=hits["report"],
        exterior_storage_bytes=scene["exterior"].bytes,
        exterior_depth_index_build_seconds=scene["exterior"].build_seconds,
        geometric_candidates=len(keep),
        candidate_budget=budget_report,
        face_storage_bytes=scene["face_depth"].bytes,
        face_depth_index_build_seconds=scene["face_depth"].build_seconds,
    )
    if not len(keep):
        report.update(candidates=0, seconds=perf_counter() - start)
        return None, report, hits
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
        "geometry_support",
        "geometry_source_support",
        "geometry_support_count",
        "geometry_conflicts",
        "geometry_occluded_views",
    ]
    output = {k: hits[k][keep].copy() for k in keys}
    output.update(
        ray_index=keep,
        ray_direction=rays[keep],
        hit_distance_m=hits["distance"][keep],
        hit_mesh_triangle_index=hits["mesh_triangle_index"][keep],
        hit_pixel_triangle=hits["pixel_triangle"][keep],
    )
    output["hit_face_pixel_triangle"] = hits["face_pixel_triangle"][keep]
    if "semantics" not in scene:
        refiner = scene["refiner"]
        scene["semantics"] = ProjectedSemantics(
            scene["cameras"],
            scene["depths"],
            scene["masks"],
            scene["dino"],
            refiner.static_observations,
            refiner.face_masks,
            exterior_surfaces=scene["exterior"].views,
            face_surfaces=scene["face_depth"].views,
        )
    descriptors, report["semantics"] = scene["semantics"].extract(output)
    output.update(descriptors)
    output["features"][~output["semantic_valid"]] = 0
    output["points"] = output["points"].astype(np.float32)
    report.update(
        candidates=len(output["points"]),
        seconds=perf_counter() - start,
        candidate_layers={
            name: int((output["geometry_layer"] == i).sum())
            for i, name in enumerate(["exterior", "static_mesh", "live_face"])
        },
    )
    return output, report, hits
