"""Index current face depth triangles and compare face and static cabin hits."""

from time import perf_counter

import numpy as np

from m2gte.perception.camera import Camera
from m2gte.perception.scene.surfaces.depth_grid import DepthSurface, ExteriorDepthIndex


class FaceROISurface:
    def __init__(self, camera, depth, mask, edge_relative=0.05, edge_absolute=0.08):
        start = perf_counter()
        mask = (
            np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0.05) & (depth < 8.0)
        )
        yy, xx = np.where(mask)
        self.full_width = camera.width
        if not len(xx):
            raise ValueError("Empty face surface")
        x0 = max(0, int(xx.min()) - 1)
        y0 = max(0, int(yy.min()) - 1)
        x1 = min(camera.width, int(xx.max()) + 2)
        y1 = min(camera.height, int(yy.max()) + 2)
        self.offset = np.array([x0, y0])
        K = camera.K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
        cropped = Camera(camera.name, K, camera.T.copy(), x1 - x0, y1 - y0)
        self.surface = DepthSurface(
            cropped,
            depth[y0:y1, x0:x1].copy(),
            mask[y0:y1, x0:x1],
            edge_relative,
            edge_absolute,
        )
        self.bytes = self.surface.bytes
        self.build_seconds = perf_counter() - start
        self.roi = (x0, y0, x1, y1)

    def sample(self, uv):
        return self.surface.sample(np.asarray(uv) - self.offset)

    def query(self, *args, **kwargs):
        result = self.surface.query(*args, **kwargs)
        local = result["pixel_triangle"]
        valid = local >= 0
        cell = local[valid] // 2
        width = self.surface.cells.shape[1]
        x = cell % width + self.offset[0]
        y = cell // width + self.offset[1]
        result["pixel_triangle"][valid] = (y * (self.full_width - 1) + x) * 2 + local[
            valid
        ] % 2
        return result


class FaceDepthIndex(ExteriorDepthIndex):
    # Reuse the exterior multi-view closest-hit implementation unchanged.
    def __init__(self, scene, options):
        start = perf_counter()
        self.views = {}
        for view, camera in scene["cameras"].items():
            if not view.startswith("V"):
                continue
            mask = scene["refiner"].face_masks[view]
            depth = scene["depths"][view]
            if not (mask & np.isfinite(depth) & (depth > 0.05) & (depth < 8.0)).any():
                continue
            self.views[view] = FaceROISurface(
                camera,
                depth,
                mask,
                options["depth_edge_relative"],
                options["depth_edge_absolute_m"],
            )
        self.build_seconds = perf_counter() - start
        self.bytes = sum(v.bytes for v in self.views.values())


class FaceMeshIndex:
    """Compare exact face triangles with the frozen interior mesh.

    The static mesh index maps the nearest cabin triangle to its source view.
    """

    def __init__(self, index, faces, block_skip=True):
        self.static_mesh = index.static_mesh
        self.mesh_proxy = index.mesh_proxy
        self.faces = faces
        self.block_skip = block_skip

    def query(self, origin, rays, near, far):
        face = self.faces.query(origin, rays, near, far, block_skip=self.block_skip)
        mesh = self.static_mesh.query(
            origin, rays, near, far, upper_bounds=face["distance"]
        )
        use_face = np.isfinite(face["distance"]) & (
            face["distance"] <= mesh["distance"]
        )
        distance = np.minimum(face["distance"], mesh["distance"])
        triangle = mesh["triangle_index"].copy()
        triangle[use_face] = -1
        source = np.full(len(rays), -1, np.int64)
        mesh_rows = (~use_face) & np.isfinite(mesh["distance"])
        source[mesh_rows] = self.mesh_proxy[triangle[mesh_rows]]
        # Geometry metadata for these rows is overwritten by the exact face hit.
        source[use_face] = 0
        return dict(
            distance=distance,
            surface_indices=source,
            mesh_triangle_index=triangle,
            use_face=use_face,
            face_hit=face,
            report=dict(face=face["report"], mesh=mesh.get("report", {})),
        )
