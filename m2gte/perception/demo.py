"""Run the geometric and learned-selection interfaces on a synthetic scene."""

from types import SimpleNamespace

import numpy as np
import torch

from m2gte import CandidateTransformer
from m2gte.perception.person.faces import associate_faces
from m2gte.perception.pipeline import parameters, select_target
from m2gte.perception.camera import Camera
from m2gte.perception.scene.surfaces.depth_grid import ExteriorDepthIndex
from m2gte.perception.scene.surfaces.face_depth import FaceDepthIndex
from m2gte.perception.scene.masks.policy import SCENE_VIEWS
from m2gte.perception.candidates.coordinates import pack_candidates
from m2gte.perception.candidates.first_hit import candidates


class CabinTriangle:
    """Analytic triangle for the demo; shares the static mesh query interface."""

    def __init__(self):
        self.triangles = np.array(
            [[[-0.65, -0.36, 3.2], [0.65, -0.36, 3.2], [0.65, 0.68, 3.2]]]
        )
        self.data = dict(
            faces=np.array([[0, 1, 2]]),
            source_frame=np.array([0], np.uint16),
            source_view=np.array([SCENE_VIEWS.index("V1")], np.uint8),
            normals=np.array([[0.0, 0.0, 1.0]]),
        )

    def query(self, origin, rays, near, far, upper_bounds):
        a, b, c = self.triangles[0]
        depth = (a[2] - origin[2]) / rays[:, 2]
        x, y = (origin + depth[:, None] * rays)[:, :2].T
        fraction_x = (x - a[0]) / (b[0] - a[0])
        fraction_y = (y - a[1]) / (c[1] - a[1])
        hit = (
            (near < depth)
            & (depth <= far)
            & (depth <= upper_bounds)
            & (0 <= fraction_y)
            & (fraction_y <= fraction_x)
            & (fraction_x <= 1)
        )
        return dict(
            distance=np.where(hit, depth, np.inf), triangle_index=np.where(hit, 0, -1)
        )


def synthetic_scene(options):
    """Provide simple camera geometry, depth maps and test patch descriptors."""
    size = 64
    K = [[80, 0, 31.5], [0, 80, 31.5], [0, 0, 1]]
    cameras = {}
    for view, x in (("V1", -0.22), ("V2", 0.22), ("F", 0), ("FL", -0.1)):
        T = np.eye(4)
        T[0, 3] = -x
        cameras[view] = Camera(view, K, T, size, size)

    eye = np.array([0.0, 0.0, 1.0])
    nodes = [
        dict(view=name, eye_mid_uv=cameras[name].project(eye[None])[0][0], origin=eye)
        for name in ("V1", "V2")
    ]
    tracks = associate_faces(nodes, cameras)
    if len(tracks) != 1:
        raise RuntimeError("Synthetic views did not associate")
    np.testing.assert_allclose(tracks[0]["origin"], eye, atol=1e-10)
    gaze = dict(origin=tracks[0]["origin"], directions=np.array([[0, 0, 1], [0, 0, 1]]))

    depths, masks, dino, faces = {}, {}, {}, {}
    yy, xx = np.meshgrid(
        np.arange(4) * 16 + 7.5, np.arange(4) * 16 + 7.5, indexing="ij"
    )
    uv = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
    for index, (view, cam) in enumerate(cameras.items()):
        cabin = view.startswith("V")
        depths[view] = np.full((size, size), 2.4 if cabin else 8.0, np.float32)
        masks[view] = np.ones((size, size), bool)
        descriptors = np.zeros((len(uv), 384), np.float16)
        descriptors[:, index] = 1
        dino[view] = dict(uv=uv, features=descriptors)
        if cabin:
            u, v = cam.project([[-0.25, 0.15, 2.4]])[0][0].round().astype(int)
            mask = np.zeros((size, size), bool)
            mask[v - 9 : v + 10, u - 9 : u + 10] = True
            faces[view] = mask

    mesh = CabinTriangle()
    cloud = dict(
        points=mesh.triangles.mean(1).astype(np.float32),
        normals=mesh.data["normals"].astype(np.float32),
        normal_valid=np.ones(1, bool),
        radius=np.zeros(1, np.float32),
        face=np.zeros(1, bool),
        cabin=np.ones(1, bool),
        source_view=mesh.data["source_view"],
        source_frame=mesh.data["source_frame"],
        geometry_layer=np.ones(1, np.uint8),
    )
    warmup = {
        0: dict(
            cameras={key: cameras[key] for key in ("V1", "V2")},
            depths={
                key: np.full((size, size), 3.2, np.float32) for key in ("V1", "V2")
            },
            masks=masks,
            dino=dino,
        )
    }
    scene = dict(
        cloud=cloud,
        mesh=mesh,
        cameras=cameras,
        depths=depths,
        masks=masks,
        dino=dino,
        refiner=SimpleNamespace(static_observations=warmup, face_masks=faces),
        exterior=ExteriorDepthIndex(
            cameras,
            depths,
            masks,
            edge_relative=options["depth_edge_relative"],
            edge_absolute=options["depth_edge_absolute_m"],
        ),
    )
    scene["face_depth"] = FaceDepthIndex(scene, options)
    return scene, gaze


def demo():
    config = parameters()["candidates"]
    options = config["first_hit"]
    scene, gaze = synthetic_scene(options)
    source, _, _ = candidates(scene, gaze, options, **config["preprocessing"])
    if source is None or not len(source["points"]):
        raise RuntimeError("Synthetic scene produced no candidates")
    layers = source["geometry_layer"]
    if set(np.unique(layers)) != {0, 1, 2}:
        raise RuntimeError("Expected exterior, static cabin and face intersections")
    for layer in (0, 1, 2):
        if not (source["semantic_valid"] & (layers == layer)).any():
            raise RuntimeError(f"Missing projected descriptors for layer {layer}")

    inputs = pack_candidates(source, gaze)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        selector = CandidateTransformer().eval()
        chosen, target = select_target(selector, inputs)
    np.testing.assert_allclose(target, source["points"][chosen], atol=1e-6)
    print(f"{len(source['points'])} candidates across all three surface types")
    print(
        f"{int(source['semantic_valid'].sum())} candidates with projected descriptors"
    )
    print(
        f"Selected candidate {chosen} at {target.round(4).tolist()} metres (synthetic)"
    )
