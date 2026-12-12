"""Build and query the static cabin mesh and retain its warm-up observation maps."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from m2gte.perception.camera import Camera
from m2gte.perception.data import load_npz


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    colors: np.ndarray


def depth_mesh(
    camera, depth, mask, scale=1.0, stride=2, edge_ratio=1.2, far=200.0, image=None
):
    if stride < 1 or int(stride) != stride:
        raise ValueError("mesh stride must be a positive integer")
    z = np.asarray(depth, dtype=np.float64) * scale
    h, w = z.shape
    if np.shape(mask) != (h, w) or (camera.height, camera.width) != (h, w):
        raise ValueError("Depth, mask and calibrated camera dimensions must agree")
    valid_full = np.asarray(mask, bool) & np.isfinite(z) & (z > 0.05) & (z < far)
    ys = np.unique(np.r_[np.arange(0, h, stride), h - 1])
    xs = np.unique(np.r_[np.arange(0, w, stride), w - 1])
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    uv = np.stack([xx, yy], -1).reshape(-1, 2)
    dep = z[yy, xx].ravel()
    valid = valid_full[yy, xx].ravel()
    ih, iw = yy.shape
    a = (np.arange(ih - 1)[:, None] * iw + np.arange(iw - 1)[None]).ravel()
    faces = np.concatenate(
        [np.stack([a, a + 1, a + iw], -1), np.stack([a + 1, a + iw + 1, a + iw], -1)]
    )
    tri_z = dep[faces]
    keep = valid[faces].all(-1) & (tri_z.max(-1) < edge_ratio * tri_z.min(-1))
    # An excluded pixel inside a stride cell must not be bridged by valid corners.
    integral = cv2.integral((~valid_full).astype(np.uint8))
    lo, hi = uv[faces].min(1), uv[faces].max(1)
    count = (
        integral[hi[:, 1] + 1, hi[:, 0] + 1]
        - integral[lo[:, 1], hi[:, 0] + 1]
        - integral[hi[:, 1] + 1, lo[:, 0]]
        + integral[lo[:, 1], lo[:, 0]]
    )
    faces = faces[keep & (count == 0)]
    used, inverse = np.unique(faces, return_inverse=True)
    vertices = camera.backproject(uv[used], dep[used])
    colors = (
        image[uv[used, 1], uv[used, 0], ::-1]
        if image is not None
        else np.zeros((len(used), 3), np.uint8)
    )
    return Mesh(
        vertices.astype(np.float32),
        inverse.reshape(-1, 3).astype(np.int32),
        uv[used],
        colors,
    )


def static_observations(report):
    warm = report.get("cabin_warmup")
    if not warm:
        return None
    root = Path(warm["cache"])
    result = {}
    for epoch in range(len(warm["frames"])):
        cams = {}
        depths = {}
        masks = {}
        dino = {}
        for path in (root / "sources" / str(epoch) / "observations").glob("*.npz"):
            data = load_npz(path)
            v = path.stem
            hh, ww = data["depth"].shape
            cams[v] = Camera(v, data["K"], data["T"], ww, hh)
            depths[v] = data["depth"]
            masks[v] = data["mask"]
            dino[v] = dict(uv=data["dino_uv"], features=data["dino_features"])
        result[epoch] = dict(cameras=cams, depths=depths, masks=masks, dino=dino)
    return result


class MeshSurface:
    def __init__(self, data):
        import open3d as o3d

        self.data = data
        self.triangles = data["vertices"][data["faces"]].astype(np.float64)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        self.scene.add_triangles(
            o3d.core.Tensor(data["vertices"], dtype=o3d.core.float32),
            o3d.core.Tensor(data["faces"].astype(np.uint32), dtype=o3d.core.uint32),
        )
        self.e1 = self.triangles[:, 1] - self.triangles[:, 0]
        self.e2 = self.triangles[:, 2] - self.triangles[:, 0]
        low = self.triangles.min(1) - 1e-9
        high = self.triangles.max(1) + 1e-9
        centres = self.triangles.mean(1)
        self.nodes = []

        def build(rows):
            node = len(self.nodes)
            self.nodes.append(None)
            lower, upper = low[rows].min(0), high[rows].max(0)
            if len(rows) <= 32:
                self.nodes[node] = (lower, upper, rows, -1, -1)
            else:
                axis = np.argmax(np.ptp(centres[rows], axis=0))
                middle = len(rows) // 2
                order = np.argpartition(centres[rows, axis], middle)
                left = build(rows[order[:middle]])
                right = build(rows[order[middle:]])
                self.nodes[node] = (lower, upper, None, left, right)
            return node

        self.root = build(np.arange(len(self.triangles)))

    def query(self, origin, directions, near, far, upper_bounds=None):
        import open3d as o3d

        origin = np.asarray(origin, float)
        directions = np.asarray(directions, float)
        start = origin[None] + directions * (near + 1e-7)
        rays = np.c_[start, directions].astype(np.float32)
        result = self.scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
        triangle = result["primitive_ids"].numpy().astype(np.int64)
        hit = triangle < len(self.triangles)
        distance = np.full(len(rays), np.inf)
        ids = np.flatnonzero(hit)
        if len(ids):
            normals = self.data["normals"][triangle[ids]]
            denominator = np.sum(directions[ids] * normals, axis=1)
            numerator = np.sum(
                (self.triangles[triangle[ids], 0] - origin) * normals, axis=1
            )
            distance[ids] = np.divide(
                numerator,
                denominator,
                out=np.full(len(ids), np.inf),
                where=abs(denominator) > 1e-12,
            )
        valid = hit & (distance > near) & (distance <= far) & np.isfinite(distance)
        # Native float32 hits are useful upper bounds, but boundary misses and
        # grazing triangles require a conservative float64 BVH verification.
        upper = (
            np.full(len(rays), float(far), np.float64)
            if upper_bounds is None
            else np.minimum(upper_bounds, far)
        )
        best = upper.copy()
        chosen = np.full(len(rays), -1, np.int64)
        ids = np.flatnonzero(valid)
        if len(ids):
            delta = origin - self.triangles[triangle[ids], 0]
            cross = np.cross(directions[ids], self.e2[triangle[ids]])
            det = np.sum(self.e1[triangle[ids]] * cross, axis=1)
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-12)
            u = np.sum(delta * cross, axis=1) * inv
            v = (
                np.sum(
                    directions[ids] * np.cross(delta, self.e1[triangle[ids]]), axis=1
                )
                * inv
            )
            accepted = (
                (abs(det) > 1e-12)
                & (u >= -1e-9)
                & (v >= -1e-9)
                & (u + v <= 1 + 1e-9)
                & (distance[ids] <= best[ids])
            )
            ids = ids[accepted]
            best[ids] = distance[ids]
            chosen[ids] = triangle[ids]

        def visit(node, ids):
            lower, upper, rows, left, right = self.nodes[node]
            d = directions[ids]
            moving = abs(d) > 1e-12
            a = np.divide(lower - origin, d, out=np.full_like(d, -np.inf), where=moving)
            b = np.divide(upper - origin, d, out=np.full_like(d, np.inf), where=moving)
            enter = np.maximum(np.minimum(a, b).max(1), near)
            exit = np.minimum(np.maximum(a, b).min(1), best[ids] + 1e-9)
            outside = ((~moving) & ((origin < lower) | (origin > upper))).any(1)
            ids = ids[(enter <= exit) & ~outside]
            if not len(ids):
                return
            if rows is None:
                visit(left, ids)
                visit(right, ids)
                return
            for start in range(0, len(ids), 128):
                rr = ids[start : start + 128]
                d = directions[rr]
                cross = np.cross(d[:, None], self.e2[rows][None])
                det = np.einsum("ti,rti->rt", self.e1[rows], cross)
                inv = np.divide(
                    1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-12
                )
                delta = origin - self.triangles[rows, 0]
                u = np.einsum("ti,rti->rt", delta, cross) * inv
                q = np.cross(delta, self.e1[rows])
                v = np.einsum("ri,ti->rt", d, q) * inv
                distance = np.einsum("ti,ti->t", self.e2[rows], q)[None] * inv
                good = (
                    (abs(det) > 1e-12)
                    & (u >= -1e-9)
                    & (v >= -1e-9)
                    & (u + v <= 1 + 1e-9)
                )
                good &= (
                    (distance > near)
                    & (distance <= far)
                    & (distance <= best[rr, None] + 1e-9)
                )
                accepted = np.where(good, distance, np.inf)
                choice = accepted.argmin(1)
                value = accepted[np.arange(len(rr)), choice]
                tri = rows[choice]
                update = np.isfinite(value) & (
                    (value < best[rr])
                    | (
                        (abs(value - best[rr]) <= 1e-10)
                        & ((chosen[rr] < 0) | (tri < chosen[rr]))
                    )
                )
                best[rr[update]] = value[update]
                chosen[rr[update]] = tri[update]

        visit(self.root, np.arange(len(rays)))
        return dict(distance=np.where(chosen >= 0, best, np.inf), triangle_index=chosen)


@lru_cache(maxsize=8)
def load_mesh_surface(path, sha256):
    file = Path(path)
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha256:
        raise ValueError("Frozen interior mesh hash mismatch")
    return MeshSurface(load_npz(file))


def mesh_proxy(cloud, mesh):
    """Cache the mapping from static triangles to warm-up observation rows."""
    from scipy.spatial import cKDTree

    layers = np.asarray(cloud["geometry_layer"])
    rows = np.flatnonzero(layers == 1)
    points = np.asarray(cloud["points"], np.float64)
    stamp = hashlib.sha256()
    for value in (
        rows,
        points[rows],
        cloud["source_frame"][rows],
        cloud["source_view"][rows],
    ):
        stamp.update(np.ascontiguousarray(value).tobytes())
    key = stamp.hexdigest()
    cache = getattr(mesh, "proxy_cache", {})
    mesh.proxy_cache = cache
    if key not in cache:
        data = mesh.data
        proxy = np.empty(len(data["faces"]), np.int64)
        centers = mesh.triangles.mean(1)
        for epoch, view in np.unique(
            np.c_[data["source_frame"], data["source_view"]], axis=0
        ):
            source = np.flatnonzero(
                (layers == 1)
                & (cloud["source_frame"] == epoch)
                & (cloud["source_view"] == view)
            )
            triangles = np.flatnonzero(
                (data["source_frame"] == epoch) & (data["source_view"] == view)
            )
            if not len(source):
                raise ValueError(
                    "Static mesh requires matching warm-up proposal provenance"
                )
            proxy[triangles] = source[
                cKDTree(points[source]).query(centers[triangles])[1]
            ]
        proxy.setflags(write=False)
        cache[key] = proxy
    return cache[key]


class StaticMeshIndex:
    """Associate frozen triangles with their source views and frames."""

    def __init__(self, cloud, mesh):
        self.static_mesh = mesh
        self.mesh_proxy = mesh_proxy(cloud, mesh)
