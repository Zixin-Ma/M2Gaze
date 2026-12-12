"""Intersect rays with valid pixel triangles without materializing whole meshes."""

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

import numpy as np
from filelock import FileLock

ROOT = Path(__file__).resolve().parent

_LIB = None


def native_library():
    global _LIB
    if _LIB is None:
        source = ROOT / "native" / "depth_cast.cpp"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        cache = Path(gettempdir()) / "m2gte-native" / digest
        cache.mkdir(parents=True, exist_ok=True)
        dll = cache / ("depth_cast.dll" if os.name == "nt" else "depth_cast.so")
        with FileLock(str(cache / ".build.lock")):
            if not dll.exists():
                temporary = dll.with_suffix(".tmp" + dll.suffix)
                compiler = os.environ.get("CXX", "g++")
                platform_flag = "-static" if os.name == "nt" else "-fPIC"
                subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        "-O3",
                        "-shared",
                        platform_flag,
                        str(source),
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                )
                temporary.replace(dll)
        _LIB = ctypes.CDLL(str(dll))
        pointer = ctypes.c_void_p
        _LIB.depth_cast.argtypes = [
            pointer,
            pointer,
            ctypes.c_int,
            ctypes.c_int,
            pointer,
            pointer,
            pointer,
            pointer,
            pointer,
            ctypes.c_int,
            pointer,
            pointer,
            pointer,
            pointer,
            ctypes.c_int,
            ctypes.c_double,
            pointer,
            ctypes.c_int,
            pointer,
            pointer,
            pointer,
            pointer,
        ]
        _LIB.depth_cast.restype = None
    return _LIB


def address(array):
    return ctypes.c_void_p(array.ctypes.data)


class DepthSurface:
    def __init__(self, camera, depth, mask, edge_relative=0.05, edge_absolute=0.08):
        start = perf_counter()
        self.camera = camera
        if not np.allclose(camera.K[2], [0, 0, 1]):
            raise ValueError("Pinhole intrinsics required")
        self.depth = np.ascontiguousarray(depth, dtype=np.float32)
        h, w = self.depth.shape
        if (h, w) != (camera.height, camera.width) or min(h, w) < 2:
            raise ValueError("Depth/camera size mismatch")
        valid = (
            np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0.05) & (depth < 200)
        )
        corners = [
            self.depth[:-1, :-1],
            self.depth[:-1, 1:],
            self.depth[1:, :-1],
            self.depth[1:, 1:],
        ]
        masks = [valid[:-1, :-1], valid[:-1, 1:], valid[1:, :-1], valid[1:, 1:]]
        self.cells = np.zeros((h - 1, w - 1), np.uint8)
        low = np.full((h - 1, w - 1), np.inf, np.float32)
        high = np.full_like(low, -np.inf)
        for part, ids in enumerate([(0, 1, 3), (0, 3, 2)]):
            zz = np.stack([corners[i] for i in ids])
            ok = np.logical_and.reduce([masks[i] for i in ids])
            mn = zz.min(0)
            mx = zz.max(0)
            ok &= (mx - mn) <= np.maximum(edge_absolute, edge_relative * mn)
            self.cells |= ok.astype(np.uint8) << part
            low = np.minimum(low, np.where(ok, mn, np.inf))
            high = np.maximum(high, np.where(ok, mx, -np.inf))
        lows = [low]
        highs = [high]
        self.level_widths = [w - 1]
        self.level_heights = [h - 1]
        while max(low.shape) > 1:
            hh, ww = low.shape
            shape = (hh + hh % 2, ww + ww % 2)
            a = np.full(shape, np.inf, np.float32)
            b = np.full(shape, -np.inf, np.float32)
            a[:hh, :ww] = low
            b[:hh, :ww] = high
            low = a.reshape(shape[0] // 2, 2, shape[1] // 2, 2).min((1, 3))
            high = b.reshape(shape[0] // 2, 2, shape[1] // 2, 2).max((1, 3))
            lows.append(low)
            highs.append(high)
            self.level_widths.append(low.shape[1])
            self.level_heights.append(low.shape[0])
        sizes = [a.size for a in lows]
        self.offset = np.asarray(np.r_[0, np.cumsum(sizes)[:-1]], np.int64)
        self.lower = np.ascontiguousarray(np.concatenate([a.ravel() for a in lows]))
        self.upper = np.ascontiguousarray(np.concatenate([a.ravel() for a in highs]))
        self.level_widths = np.asarray(self.level_widths, np.int32)
        self.level_heights = np.asarray(self.level_heights, np.int32)
        self.K = np.ascontiguousarray(camera.K, np.float64)
        self.K_inverse = np.ascontiguousarray(np.linalg.inv(camera.K))
        self.build_seconds = perf_counter() - start
        self.bytes = sum(
            a.nbytes
            for a in [
                self.depth,
                self.cells,
                self.lower,
                self.upper,
                self.offset,
                self.level_widths,
                self.level_heights,
            ]
        )

    def sample(self, uv):
        """Camera Z on the exact valid triangles used by native ray casting.

        Screen barycentric weights interpolate inverse Z, not Z. At triangle
        and pixel edges either incident valid triangle can provide evidence.
        No expanded mesh, new depth map or camera ray cast is needed.
        """
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        h, w = self.depth.shape
        eps = 1e-8
        finite = np.isfinite(uv).all(1)
        bounded = (
            finite
            & (uv[:, 0] >= -eps)
            & (uv[:, 0] <= w - 1 + eps)
            & (uv[:, 1] >= -eps)
            & (uv[:, 1] <= h - 1 + eps)
        )
        q = np.clip(np.where(finite[:, None], uv, 0), [0, 0], [w - 1, h - 1])
        base = np.minimum(np.floor(q).astype(np.int64), [w - 2, h - 2])
        observed = np.zeros(len(q), np.float64)
        safe = np.zeros(len(q), bool)
        for dx, dy in [(0, 0), (-1, 0), (0, -1), (-1, -1)]:
            rows = np.flatnonzero(bounded & ~safe)
            if not len(rows):
                break
            p = base[rows] + [dx, dy]
            u, v = (q[rows] - p).T
            eligible = (
                (p[:, 0] >= 0)
                & (p[:, 0] < w - 1)
                & (p[:, 1] >= 0)
                & (p[:, 1] < h - 1)
                & (u >= -eps)
                & (u <= 1 + eps)
                & (v >= -eps)
                & (v <= 1 + eps)
            )
            rows = rows[eligible]
            p = p[eligible]
            u = np.clip(u[eligible], 0, 1)
            v = np.clip(v[eligible], 0, 1)
            x, y = p.T
            flags = self.cells[y, x]
            upper = (v <= u + eps) & ((flags & 1) != 0)
            lower = (u <= v + eps) & ((flags & 2) != 0)
            valid = upper | lower
            weights = np.where(
                upper[:, None], np.c_[1 - u, u - v, v], np.c_[1 - v, u, v - u]
            )
            zz = np.c_[
                self.depth[y, x],
                np.where(upper, self.depth[y, x + 1], self.depth[y + 1, x + 1]),
                np.where(upper, self.depth[y + 1, x + 1], self.depth[y + 1, x]),
            ].astype(np.float64)
            inverse = np.divide(
                1.0, zz, out=np.zeros_like(zz), where=np.isfinite(zz) & (zz > 0)
            )
            inverse = (weights * inverse).sum(1)
            valid &= np.isfinite(inverse) & (inverse > 0)
            observed[rows[valid]] = 1.0 / inverse[valid]
            safe[rows[valid]] = True
        return observed, safe

    def query(
        self,
        origin,
        directions,
        near=0.2,
        far=200.0,
        upper_bounds=None,
        block_skip=True,
    ):
        function = native_library().depth_cast
        start = perf_counter()
        origin = np.asarray(origin, np.float64)
        directions = np.asarray(directions, np.float64)
        if (
            origin.shape != (3,)
            or not np.isfinite(origin).all()
            or directions.ndim != 2
            or directions.shape[1] != 3
            or not np.isfinite(directions).all()
        ):
            raise ValueError("Invalid rays")
        norms = np.linalg.norm(directions, axis=1)
        if (norms < 1e-8).any() or not 0 <= near < far:
            raise ValueError("Invalid ray bounds/direction")
        directions = directions / norms[:, None]
        cam_origin = np.ascontiguousarray(
            self.camera.T[:3, :3] @ origin + self.camera.T[:3, 3]
        )
        cam_directions = np.ascontiguousarray(directions @ self.camera.T[:3, :3].T)
        n = len(directions)
        distance = np.empty(n, np.float64)
        cells = np.empty(n, np.int64)
        normal = np.empty((n, 3), np.float64)
        counters = np.empty((n, 4), np.int64)
        if upper_bounds is not None:
            upper_bounds = np.asarray(upper_bounds, np.float64)
            if upper_bounds.shape != (n,) or np.isnan(upper_bounds).any():
                raise ValueError("Expected one non-NaN upper bound per ray")
        limits = np.ascontiguousarray(
            np.full(n, far) if upper_bounds is None else np.minimum(upper_bounds, far),
            dtype=np.float64,
        )
        function(
            address(self.depth),
            address(self.cells),
            self.camera.width,
            self.camera.height,
            address(self.lower),
            address(self.upper),
            address(self.offset),
            address(self.level_widths),
            address(self.level_heights),
            len(self.offset),
            address(self.K),
            address(self.K_inverse),
            address(cam_origin),
            address(cam_directions),
            n,
            near,
            address(limits),
            int(block_skip),
            address(distance),
            address(cells),
            address(normal),
            address(counters),
        )
        return dict(
            distance=distance,
            pixel_triangle=cells,
            normals=normal @ self.camera.T[:3, :3],
            report=dict(
                query_seconds=perf_counter() - start,
                node_visits=int(counters[:, 0].sum()),
                blocks_skipped=int(counters[:, 1].sum()),
                pixel_cells_checked=int(counters[:, 2].sum()),
                triangle_tests=int(counters[:, 3].sum()),
                block_skip=bool(block_skip),
            ),
        )

    def proposal_centers(self, stride=2, pixel_origin=(0, 0)):
        """Centers of valid depth triangles, only for proposing ray directions.

        The full-resolution depth hierarchy remains the intersection geometry.
        No triangle vertices or exterior BVH are stored for these proposals.
        """
        if int(stride) != stride or stride < 1:
            raise ValueError("Positive integer center stride required")
        stride = int(stride)
        phase = tuple((-int(v)) % stride for v in pixel_origin)
        key = stride if phase == (0, 0) else (stride, phase)
        cache = getattr(self, "_proposal_centers", {})
        self._proposal_centers = cache
        if key not in cache:
            y, x = np.mgrid[
                phase[1] : self.cells.shape[0] : stride,
                phase[0] : self.cells.shape[1] : stride,
            ]
            x, y = x.ravel(), y.ravel()
            flags = self.cells[y, x]
            pieces = []
            for part, corners in enumerate(
                [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))]
            ):
                good = (flags & (1 << part)) != 0
                xx, yy = x[good], y[good]
                if not len(xx):
                    continue
                vertices = [
                    self.camera.backproject(
                        np.c_[xx + dx, yy + dy], self.depth[yy + dy, xx + dx]
                    )
                    for dx, dy in corners
                ]
                pieces.append(np.mean(vertices, axis=0))
            cache[key] = (
                np.concatenate(pieces) if pieces else np.empty((0, 3))
            ).astype(np.float32)
            cache[key].setflags(write=False)
        return cache[key]


class ExteriorDepthIndex:
    def __init__(self, cameras, depths, masks, **options):
        self.views = {
            v: DepthSurface(cameras[v], depths[v], masks[v], **options)
            for v in cameras
            if not v.startswith("V")
        }
        self.build_seconds = sum(s.build_seconds for s in self.views.values())
        self.bytes = sum(s.bytes for s in self.views.values())

    def query(
        self,
        origin,
        directions,
        near=0.2,
        far=200.0,
        upper_bounds=None,
        block_skip=True,
    ):
        from m2gte.perception.scene.masks.policy import SCENE_VIEWS

        start = perf_counter()
        n = len(directions)
        best = np.full(n, np.inf)
        view = np.full(n, -1, np.int16)
        pixel = np.full(n, -1, np.int64)
        normal = np.zeros((n, 3))
        stats = dict(
            node_visits=0, blocks_skipped=0, pixel_cells_checked=0, triangle_tests=0
        )
        for name, surface in self.views.items():
            upper = np.minimum(best, far)
            if upper_bounds is not None:
                upper = np.minimum(upper, upper_bounds)
            result = surface.query(origin, directions, near, far, upper, block_skip)
            update = result["distance"] < best
            best[update] = result["distance"][update]
            view[update] = SCENE_VIEWS.index(name)
            pixel[update] = result["pixel_triangle"][update]
            normal[update] = result["normals"][update]
            for k in stats:
                stats[k] += result["report"][k]
        return dict(
            distance=best,
            source_view=view,
            pixel_triangle=pixel,
            normals=normal,
            report=dict(
                **stats,
                query_seconds=perf_counter() - start,
                block_skip=bool(block_skip)
            ),
        )
