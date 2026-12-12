"""Select additional ray directions from face and exterior depth triangles."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from m2gte.perception.candidates.coordinates import gaze_rotation
from m2gte.perception.candidates.rays import (
    angular_representatives,
    axis_dense_rays,
    density_profile,
)


class ConeCenterSelector:
    def __init__(self, block_size=16, lazy_cache=False):
        if block_size not in (8, 16, 32):
            raise ValueError("Expected an 8/16/32-cell block")
        self.level = int(np.log2(block_size))
        self.block_size = block_size
        self.bounds = {}
        self.lazy_cache = lazy_cache
        self.center_cache = {}
        self.last_report = {}

    def block_bounds(self, surface, level):
        key = (id(surface), level)
        if key not in self.bounds:
            width = int(surface.level_widths[level])
            height = int(surface.level_heights[level])
            size = 1 << level
            count = width * height
            offset = int(surface.offset[level])
            lo = surface.lower[offset : offset + count].astype(np.float64)
            hi = surface.upper[offset : offset + count].astype(np.float64)
            y, x = np.indices((height, width))
            x = x.ravel()
            y = y.ravel()
            valid = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi >= lo)
            centers = np.zeros((count, 3))
            radius = np.zeros(count)
            ids = np.flatnonzero(valid)
            if len(ids):
                x0 = x[ids] * size
                y0 = y[ids] * size
                x1 = np.minimum(x0 + size, surface.cells.shape[1])
                y1 = np.minimum(y0 + size, surface.cells.shape[0])
                # The 8 corners contain the whole truncated image frustum.
                pixels = np.stack(
                    [np.c_[x0, y0], np.c_[x1, y0], np.c_[x0, y1], np.c_[x1, y1]], axis=1
                )
                pixels = np.tile(pixels, (1, 2, 1))
                depths = np.c_[
                    np.repeat(lo[ids, None], 4, axis=1),
                    np.repeat(hi[ids, None], 4, axis=1),
                ]
                corners = surface.camera.backproject(
                    pixels.reshape(-1, 2), depths.ravel()
                ).reshape(-1, 8, 3)
                c = corners.mean(1)
                r = np.linalg.norm(corners - c[:, None], axis=2).max(1)
                # Also enclose the float32-rounded triangle centers.
                r += 2e-5 + np.max(np.abs(corners), axis=(1, 2)) * 2e-7
                centers[ids] = c
                radius[ids] = r
            self.bounds[key] = (centers, radius, valid, width, height)
        return self.bounds[key]

    @staticmethod
    def sphere_keep(center, radius, origin, axes, forward, half_angle_deg, near, far):
        delta = center - origin
        distance = np.linalg.norm(delta, axis=1)
        keep = (distance + radius > near - 1e-9) & (distance - radius <= far + 1e-9)
        keep &= delta @ forward + radius >= -1e-9
        inside = distance <= radius + 1e-9
        ratio = np.minimum(1.0, radius / np.maximum(distance, 1e-12))
        angle = np.deg2rad(half_angle_deg)
        threshold = (
            np.cos(angle) * np.sqrt(np.maximum(0.0, 1 - ratio * ratio))
            - np.sin(angle) * ratio
        )
        cosine = (delta @ axes.T) / np.maximum(distance[:, None], 1e-12)
        keep &= inside | (cosine.max(1) >= threshold - 1e-10)
        return keep

    def selected_cells(
        self, surface, origin, directions, half_angle_deg, near, far, gaze_weights=None
    ):
        rotation, axes = gaze_rotation(directions, gaze_weights=gaze_weights)
        final_level = min(self.level, len(surface.level_widths) - 1)
        x = np.array([0], np.int64)
        y = np.array([0], np.int64)
        tested = kept = 0
        for level in range(len(surface.level_widths) - 1, final_level - 1, -1):
            centers, radius, valid, width, height = self.block_bounds(surface, level)
            ids = y * width + x
            good = valid[ids]
            x, y, ids = x[good], y[good], ids[good]
            tested += len(ids)
            if len(ids):
                good = self.sphere_keep(
                    centers[ids],
                    radius[ids],
                    np.asarray(origin),
                    axes,
                    rotation[2],
                    half_angle_deg,
                    near,
                    far,
                )
                x, y = x[good], y[good]
                kept += int(good.sum())
            if not len(x):
                break
            if level > final_level:
                width2 = int(surface.level_widths[level - 1])
                height2 = int(surface.level_heights[level - 1])
                xx = (x[:, None] * 2 + np.array([0, 1, 0, 1])).ravel()
                yy = (y[:, None] * 2 + np.array([0, 0, 1, 1])).ravel()
                good = (xx < width2) & (yy < height2)
                x, y = xx[good], yy[good]
        return (
            x,
            y,
            1 << final_level,
            dict(block_tests=tested, blocks_kept=kept, leaf_blocks=len(x)),
        )

    def centers(
        self,
        surface,
        origin,
        directions,
        half_angle_deg,
        near,
        far,
        stride=2,
        gaze_weights=None,
        pixel_origin=(0, 0),
    ):
        if int(stride) != stride or stride < 1:
            raise ValueError("Positive integer center stride required")
        stride = int(stride)
        if self.block_size % stride:
            raise ValueError("Block size must preserve the global stride grid")
        x, y, size, report = self.selected_cells(
            surface, origin, directions, half_angle_deg, near, far, gaze_weights
        )
        if not len(x):
            return np.empty((0, 3), np.float32), np.empty(0, np.int64), report
        phase = tuple((-int(v)) % stride for v in pixel_origin)
        cache = self.center_cache.setdefault((id(surface), stride, phase), {})
        width = int(np.ceil(surface.cells.shape[1] / size))
        requested = (y * width + x).copy()
        if self.lazy_cache:
            missing = np.array([int(v) not in cache for v in requested])
            x, y = x[missing], y[missing]
        dy, dx = np.mgrid[0:size:stride, 0:size:stride]
        dx += phase[0]
        dy += phase[1]
        xx = (x[:, None] * size + dx.ravel()).ravel()
        yy = (y[:, None] * size + dy.ravel()).ravel()
        h, w = surface.cells.shape
        good = (xx < w) & (yy < h)
        xx, yy = xx[good], yy[good]
        order = np.argsort(yy * w + xx)
        xx, yy = xx[order], yy[order]
        flags = surface.cells[yy, xx]
        pieces = []
        identities = []
        for part, corners in enumerate(
            [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))]
        ):
            good = (flags & (1 << part)) != 0
            xpart, ypart = xx[good], yy[good]
            if not len(xpart):
                continue
            vertices = [
                surface.camera.backproject(
                    np.c_[xpart + dx, ypart + dy], surface.depth[ypart + dy, xpart + dx]
                )
                for dx, dy in corners
            ]
            pieces.append(np.mean(vertices, axis=0))
            identities.append((ypart * w + xpart) * 2 + part)
        centers = (np.concatenate(pieces) if pieces else np.empty((0, 3))).astype(
            np.float32
        )
        ids = np.concatenate(identities) if identities else np.empty(0, np.int64)
        generated = len(centers)
        if self.lazy_cache:
            # Backproject missing blocks in one batch, then keep their small
            # center arrays. Recover the part-first, row-major order on read.
            cell = ids // 2
            tile = (cell // w // size) * width + (cell % w // size)
            order = np.argsort(tile, kind="stable")
            ordered = tile[order]
            unique, begin = np.unique(ordered, return_index=True)
            end = np.r_[begin[1:], len(order)]
            for key, a, b in zip(unique, begin, end):
                rows = order[a:b]
                cache[int(key)] = (centers[rows], ids[rows])
            for key in requested:
                if int(key) not in cache:
                    cache[int(key)] = (
                        np.empty((0, 3), np.float32),
                        np.empty(0, np.int64),
                    )
            centers = np.concatenate([cache[int(v)][0] for v in requested])
            ids = np.concatenate([cache[int(v)][1] for v in requested])
            order = np.lexsort((ids // 2, ids % 2))
            centers, ids = centers[order], ids[order]
        report["generated_centers"] = len(centers)
        report["newly_backprojected_centers"] = generated
        return centers, ids, report


def center_arrays(scene, gaze, options, selector, half_angle_deg):
    start = perf_counter()
    points, flags, statistics = [], [], []
    for domain, views in [
        ("face", scene["face_depth"].views),
        ("exterior", scene["exterior"].views),
    ]:
        for view, wrapped in views.items():
            surface = wrapped.surface if domain == "face" else wrapped
            pixel_origin = wrapped.offset if domain == "face" else (0, 0)
            if options["surface_center_selection"] == "conservative_blocks":
                centers, _, report = selector.centers(
                    surface,
                    gaze["origin"],
                    gaze["directions"],
                    half_angle_deg,
                    options["near_m"],
                    options["far_m"],
                    options["surface_center_stride"],
                    gaze.get("gaze_weights"),
                    pixel_origin=pixel_origin,
                )
            else:
                centers = surface.proposal_centers(
                    options["surface_center_stride"], pixel_origin=pixel_origin
                )
                report = dict(generated_centers=len(centers))
            points.append(centers)
            flags.append(np.full(len(centers), domain == "face", bool))
            statistics.append(
                dict(domain=domain, view=view, centers=len(centers), **report)
            )
    xyz = np.concatenate(points) if points else np.empty((0, 3), np.float32)
    face = np.concatenate(flags) if flags else np.empty(0, bool)
    return (
        xyz,
        face,
        dict(center_seconds=perf_counter() - start, block_statistics=statistics),
    )


def generate_rays(scene, gaze, options, half_angle_deg=20.0):
    start = perf_counter()
    if options.get("surface_center_selection") not in ("full", "conservative_blocks"):
        raise ValueError("Unknown surface-center selection")
    face_step = float(options["face_center_step_deg"])
    if not np.isfinite(face_step) or not 0 < face_step <= options["angular_step_deg"]:
        raise ValueError(
            "Face angular step must be positive and no larger than the general step"
        )
    block_size = options.get("surface_center_block_size", 16)
    selectors = scene.setdefault("cone_center_selectors", {})
    if block_size not in selectors:
        selectors[block_size] = ConeCenterSelector(block_size)
    points, physical_face, report = center_arrays(
        scene, gaze, options, selectors[block_size], half_angle_deg
    )
    rows = np.flatnonzero(physical_face)
    preserve = np.zeros(len(points), bool)
    selected = np.empty(0, np.int64)
    if options["preserve_face_rays"]:
        profile = density_profile(
            half_angle_deg,
            options["axis_density_function"],
            options["axis_density_sigma_deg"],
            options["axis_density_amplitude"],
            options["axis_density_floor"],
        )
        selected = angular_representatives(
            SimpleNamespace(points=points[rows]),
            gaze["origin"],
            gaze["directions"],
            face_step,
            half_angle_deg,
            options["near_m"],
            options["far_m"],
            [0, 0.4 * half_angle_deg, 0.8 * half_angle_deg, half_angle_deg],
            [2, 1, 0.5],
            axis_dense=True,
            density=profile,
            gaze_weights=gaze.get("gaze_weights"),
        )
        preserve[rows[selected]] = True
    proposal = SimpleNamespace(points=points, source_indices=np.arange(len(points)))
    rays, sampling = axis_dense_rays(
        dict(face=preserve),
        proposal,
        gaze["origin"],
        gaze["directions"],
        half_angle_deg=half_angle_deg,
        angular_step_deg=options["angular_step_deg"],
        near_m=options["near_m"],
        far_m=options["far_m"],
        preserve_face_rays=options["preserve_face_rays"],
        axis_density_angles_deg=(
            0,
            0.4 * half_angle_deg,
            0.8 * half_angle_deg,
            half_angle_deg,
        ),
        axis_density_weights=(2, 1, 0.5),
        axis_density_function=options["axis_density_function"],
        axis_density_sigma_deg=options["axis_density_sigma_deg"],
        axis_density_amplitude=options["axis_density_amplitude"],
        axis_density_floor=options["axis_density_floor"],
        gaze_weights=gaze.get("gaze_weights"),
    )
    report.update(
        sampling,
        total_rays=len(rays),
        proposal_points=len(points),
        face_center_proposals=len(rows),
        exterior_proposal_points=int((~physical_face).sum()),
        static_center_proposals=0,
        selected_face_centers=len(selected),
        face_center_step_deg=face_step,
        surface_center_stride=options["surface_center_stride"],
        surface_center_selection=options["surface_center_selection"],
        cone_block_size=block_size,
        preserved_face_rays=sampling["preserved_face_center_rays"],
        ratio_fixed=False,
        intersection_geometry="full frozen mesh, face depth triangles, and full-resolution exterior depth surfaces",
        ray_generation_seconds=perf_counter() - start,
    )
    return rays, report
