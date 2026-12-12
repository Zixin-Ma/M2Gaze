"""Fuse visible-view DINOv3 features by bilinear patch interpolation."""

import numpy as np

from m2gte.perception.camera import unit
from m2gte.perception.scene.masks.policy import SCENE_VIEWS


def camera_front_fov(camera, points):
    """Front is camera CV +Z, regardless of vehicle-axis direction."""
    uv, z = camera.project(points)
    visible = np.isfinite(uv).all(1) & np.isfinite(z) & (z > 0)
    visible &= (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    return uv, z, visible


class PatchMap:
    """Rectilinear token centres, retaining holes caused by image masks."""

    def __init__(self, data, mask):
        uv = np.asarray(data["uv"])
        self.features = np.asarray(data["features"], np.float32)
        self.mask = mask
        self.cols = max(1, int(np.ceil((mask.shape[1] - 7.5) / 16)))
        self.rows = max(1, int(np.ceil((mask.shape[0] - 7.5) / 16)))
        self.token_grid = np.full((self.rows, self.cols), -1, np.int32)
        # DINOv3 S/16 pads without resizing. Excluded tokens remain holes,
        # rather than being replaced by a nearest token elsewhere in the image.
        if len(uv):
            xy = np.rint((uv - 7.5) / 16).astype(int)
            if not np.allclose(xy * 16 + 7.5, uv, atol=1e-4):
                raise ValueError(
                    "DINO token centres must match the S/16 padded image grid"
                )
            h, w = mask.shape
            pixel = np.floor(uv + 0.5).astype(int)
            valid = (
                (pixel[:, 0] >= 0)
                & (pixel[:, 0] < w)
                & (pixel[:, 1] >= 0)
                & (pixel[:, 1] < h)
            )
            valid[valid] &= mask[pixel[valid, 1], pixel[valid, 0]]
            valid &= np.isfinite(self.features).all(1) & (
                np.linalg.norm(self.features, axis=1) > 1e-8
            )
            # Only these grid cells can be requested after sample's clipping.
            valid &= (
                (xy[:, 0] >= 0)
                & (xy[:, 0] < self.cols)
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < self.rows)
            )
            retained = np.flatnonzero(valid)
            cells = xy[retained, 1] * self.cols + xy[retained, 0]
            # Match dictionary overwrite semantics even with duplicate centres:
            # the last valid token wins, regardless of the supplied token order.
            np.maximum.at(self.token_grid.ravel(), cells, retained.astype(np.int32))

    def sample(self, uv):
        q = (np.asarray(uv) - 7.5) / 16
        q = np.clip(q, [0, 0], [self.cols - 1, self.rows - 1])
        lo = np.floor(q).astype(int)
        delta = q - lo
        offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        corners = np.minimum(lo[:, None] + offsets, [self.cols - 1, self.rows - 1])
        x, y = delta.T
        weights = np.stack(
            [(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y], 1
        ).astype(np.float32)
        if (lo < 0).any():
            # Guard invalid projections before indexing the patch grid.
            indices = np.full((len(uv), 4), -1, np.int32)
            available = (corners >= 0).all(2)
            indices[available] = self.token_grid[
                corners[:, :, 1][available], corners[:, :, 0][available]
            ]
        else:
            indices = self.token_grid[corners[:, :, 1], corners[:, :, 0]]
        weights[indices < 0] = 0
        total = weights.sum(1)
        valid = total > 1e-8
        weights /= np.maximum(total[:, None], 1e-8)
        descriptor = np.zeros((len(uv), 384), np.float32)
        for j in range(4):
            keep = indices[:, j] >= 0
            descriptor[keep] += self.features[indices[keep, j]] * weights[keep, j, None]
        descriptor = unit(descriptor).astype(np.float32)
        valid &= np.linalg.norm(descriptor, axis=1) > 0.5
        return descriptor, valid, indices, weights


class ProjectedSemantics:
    def __init__(
        self,
        cameras,
        depths,
        masks,
        dino,
        static_observations=None,
        face_masks=None,
        exterior_surfaces=None,
        face_surfaces=None,
    ):
        self.current = dict(cameras=cameras, depths=depths, masks=masks, dino=dino)
        self.static = static_observations or {}
        self.face_masks = face_masks
        self.maps = {}
        # Share the very same cells/edge policy as first-hit geometry.
        if exterior_surfaces is None:
            from m2gte.perception.scene.surfaces.depth_grid import ExteriorDepthIndex

            exterior_surfaces = ExteriorDepthIndex(cameras, depths, masks).views
        self.exterior_surfaces = exterior_surfaces
        self.face_surfaces = face_surfaces

    def extract(self, cloud):
        n = len(cloud["points"])
        nv = len(SCENE_VIEWS)
        result = dict(
            features=np.zeros((n, 384), np.float32),
            semantic_valid=np.zeros(n, bool),
            semantic_visible_support=np.zeros(n, np.uint16),
            semantic_support=np.zeros(n, np.uint16),
            semantic_uv=np.full((n, nv, 2), -1, np.float32),
            semantic_view_weights=np.zeros((n, nv), np.float32),
            semantic_token_indices=np.full((n, nv, 4), -1, np.int32),
            semantic_token_weights=np.zeros((n, nv, 4), np.float32),
            semantic_depth_residual_m=np.full((n, nv), -1, np.float32),
        )
        layers = cloud.get("geometry_layer", np.zeros(n, np.uint8))
        seen_fov = np.zeros(n, bool)
        seen_depth = np.zeros(n, bool)
        seen_continuous = np.zeros(n, bool)
        per_view = []
        epochs = cloud.get("source_frame", np.full(n, 65535, np.uint16))
        context_epoch = np.where(layers == 1, np.asarray(epochs, np.int32), -1)
        groups = np.unique(np.c_[context_epoch, cloud["cabin"], layers], axis=0)
        for epoch, cabin, layer in groups:
            rows = np.flatnonzero(
                (context_epoch == epoch)
                & (cloud["cabin"] == bool(cabin))
                & (layers == layer)
            )
            context = self.static.get(int(epoch)) if epoch >= 0 else self.current
            if context is None:
                raise ValueError("Static semantics require warm-up image feature maps")
            masks = (
                self.face_masks
                if layer == 2 and self.face_masks is not None
                else context["masks"]
            )
            for view, camera in context["cameras"].items():
                if view.startswith("V") != bool(cabin):
                    continue
                j = SCENE_VIEWS.index(view)
                uv, z, in_fov = camera_front_fov(camera, cloud["points"][rows])
                if not cabin:
                    observed, safe = self.exterior_surfaces[view].sample(uv)
                    raw_safe = safe.copy()
                elif layer == 2 and self.face_surfaces is not None:
                    if view in self.face_surfaces:
                        observed, safe = self.face_surfaces[view].sample(uv)
                    else:
                        observed, safe = np.zeros(len(uv)), np.zeros(len(uv), bool)
                    raw_safe = safe.copy()
                else:
                    observed, raw_safe, safe = sample_depth_with_validity(
                        context["depths"][view], masks[view], uv
                    )
                seen_fov[rows] |= in_fov
                seen_depth[rows] |= raw_safe & in_fov
                continuous = safe & in_fov
                seen_continuous[rows] |= continuous
                tolerance = (
                    np.maximum(0.025, 0.005 * z)
                    if cabin
                    else np.maximum(0.08, 0.01 * z)
                )
                safe &= in_fov & (abs(observed - z) < tolerance)
                retained = rows[safe]
                projection = uv[safe]
                audit = dict(
                    epoch=int(epoch),
                    layer=int(layer),
                    view=view,
                    projections=len(rows),
                    front_fov=int(in_fov.sum()),
                    valid_depth=int((raw_safe & in_fov).sum()),
                    continuous_depth=int(continuous.sum()),
                    depth_agreement=len(retained),
                    DINO_valid=0,
                )
                per_view.append(audit)
                if not len(retained):
                    continue
                result["semantic_visible_support"][retained] |= np.uint16(1 << j)
                result["semantic_uv"][retained, j] = projection
                result["semantic_depth_residual_m"][retained, j] = abs(
                    observed[safe] - z[safe]
                )
                if view not in context["dino"]:
                    continue
                key = (int(epoch), int(layer), view)
                if key not in self.maps:
                    self.maps[key] = PatchMap(context["dino"][view], masks[view])
                descriptor, valid, indices, weights = self.maps[key].sample(projection)
                result["semantic_token_indices"][retained, j] = indices
                result["semantic_token_weights"][retained, j] = weights
                retained = retained[valid]
                audit["DINO_valid"] = len(retained)
                result["features"][retained] += descriptor[valid]
                result["semantic_support"][retained] |= np.uint16(1 << j)
                result["semantic_view_weights"][retained, j] = 1
        count = result["semantic_view_weights"].sum(1)
        result["semantic_view_weights"] /= np.maximum(count[:, None], 1)
        result["features"] = unit(result["features"]).astype(np.float32)
        result["semantic_valid"] = (count > 0) & (
            np.linalg.norm(result["features"], axis=1) > 0.5
        )
        visible = result["semantic_visible_support"] != 0
        reason = np.zeros(n, np.uint8)
        reason[~result["semantic_valid"]] = 6
        reason[~result["semantic_valid"] & (count == 0)] = 5
        reason[~visible] = 4
        reason[~seen_continuous] = 3
        reason[~seen_depth] = 2
        reason[~seen_fov] = 1
        result["semantic_failure_code"] = reason
        names = {
            0: "valid",
            1: "no_front_FOV",
            2: "no_valid_depth_mask_support",
            3: "depth_discontinuity",
            4: "depth_disagreement",
            5: "missing_DINO_map_or_local_tokens",
            6: "descriptor_cancellation",
        }
        report = dict(
            feature_dimension=384,
            valid_candidates=int(result["semantic_valid"].sum()),
            missing_semantics=int((~result["semantic_valid"]).sum()),
            multiview_semantics=int((count > 1).sum()),
            projection_views=SCENE_VIEWS,
            failure_counts={
                name: int((reason == code).sum()) for code, name in names.items()
            },
            failure_codes=names,
            per_view_diagnostics=per_view,
            visibility=(
                "positive camera depth, image bounds; exterior and live faces use the same valid pixel triangles as ray casting; frozen interior uses warm-up depth agreement; source view never forced"
                if self.face_surfaces is not None
                else "positive camera depth, image bounds; exterior uses the same valid pixel triangles as ray casting; cabin uses depth agreement; source view never forced"
            ),
            sampling="bilinear at reprojected final candidate; masked/missing token corners excluded; no distant nearest-token fallback",
            fusion="L2-normalized per-view descriptors; equal visible-view mean, then L2 normalization",
            image_source="warm-up images for frozen interior; current images for live faces and the exterior",
            missing_policy="keep geometric candidate, zero descriptor and explicit semantic_valid=false",
        )
        return result, report


def sample_depth_with_validity(depth, mask, uv):
    """Bilinear sample only where the complete support has valid depth."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    h, w = depth.shape
    safe = np.isfinite(uv).all(1)
    p = np.floor(np.where(safe[:, None], uv, 0)).astype(int)
    safe &= (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    p = np.clip(p, [0, 0], [w - 2, h - 2])
    x, y = p.T
    four = np.stack(
        [depth[y, x], depth[y, x + 1], depth[y + 1, x], depth[y + 1, x + 1]], 1
    )
    valid = np.stack(
        [mask[y, x], mask[y, x + 1], mask[y + 1, x], mask[y + 1, x + 1]], 1
    ).all(1)
    safe &= valid & np.isfinite(four).all(1) & (four.min(1) > 0.05)
    continuous = safe & (four.max(1) < 1.1 * four.min(1))
    u, v = (uv - p).T
    value = np.sum(
        np.nan_to_num(four)
        * np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1),
        1,
    )
    return value, safe, continuous
