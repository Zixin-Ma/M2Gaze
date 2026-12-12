"""Fit metric depth scales and check triangulation uncertainty."""

from itertools import combinations

import cv2
import numpy as np

from m2gte.perception.camera import transform, triangulate


def fit_log_scale(predicted, metric, min_anchors=8):
    """Robust multiplicative correction of metric MoGe z. No unconstrained shift.

    Bounds are a quality gate: rejected estimates keep scale=1 and low confidence.
    """
    predicted, metric = np.asarray(predicted), np.asarray(metric)
    ok = (
        np.isfinite(predicted)
        & np.isfinite(metric)
        & (predicted > 0.05)
        & (metric > 0.05)
    )
    logs = np.log(metric[ok] / predicted[ok])
    if len(logs) < min_anchors:
        return {
            "scale": 1.0,
            "confidence": 0.15,
            "anchors": int(len(logs)),
            "log_mad": None,
            "status": "metric_prior",
        }
    med = np.median(logs)
    mad = 1.4826 * np.median(np.abs(logs - med))
    inliers = np.abs(logs - med) < max(0.08, 3 * mad)
    scale = float(np.exp(np.median(logs[inliers])))
    if not 0.25 <= scale <= 4 or mad > 0.5 or inliers.sum() < min_anchors:
        return {
            "scale": 1.0,
            "confidence": 0.1,
            "anchors": int(inliers.sum()),
            "log_mad": float(mad),
            "status": "rejected",
        }
    confidence = float(
        np.clip(np.exp(-4 * mad) * min(1.0, inliers.sum() / 30), 0.2, 1.0)
    )
    return {
        "scale": scale,
        "confidence": confidence,
        "anchors": int(inliers.sum()),
        "log_mad": float(mad),
        "status": "calibrated",
    }


def calibrate_depths(images, cameras, depths, masks, max_features=1500):
    """SIFT matches -> known-baseline triangulation -> per-view robust scale.

    Images, depth, masks and intrinsics have identical resized/undistorted pixels.
    No eye origins, gaze directions, target positions or target pixels are used.
    """
    sift = cv2.SIFT_create(nfeatures=max_features)
    features = {}
    for v, img in images.items():
        # Match only retained scene pixels, including complete descriptor support.
        sift_mask = (
            cv2.erode(masks[v].astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
        )
        kp, desc = sift.detectAndCompute(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), sift_mask
        )
        features[v] = (kp, desc)
    samples = {v: ([], []) for v in images}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for a, b in combinations(images, 2):
        ka, da = features[a]
        kb, db = features[b]
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            continue
        matches = matcher.knnMatch(da, db, k=2)
        reverse = matcher.match(db, da)
        reverse_map = {m.queryIdx: m.trainIdx for m in reverse}
        for pair in matches:
            if len(pair) != 2:
                continue
            m, second = pair
            if (
                m.distance >= 0.7 * second.distance
                or reverse_map.get(m.trainIdx) != m.queryIdx
            ):
                continue
            uv = [ka[m.queryIdx].pt, kb[m.trainIdx].pt]
            # Both observations must belong to valid geometry before triangulation.
            eligible = True
            for view, pixel in zip((a, b), uv):
                u, v = np.rint(pixel).astype(int)
                h, w = depths[view].shape
                if (
                    not (1 <= u < w - 1 and 1 <= v < h - 1)
                    or not masks[view][v - 1 : v + 2, u - 1 : u + 2].all()
                ):
                    eligible = False
            if not eligible:
                continue
            tri = triangulate(
                [cameras[a], cameras[b]], uv, max_error=2.5, min_angle_deg=1.5
            )
            if tri is None:
                continue
            for view, pixel in zip((a, b), uv):
                u, v = np.rint(pixel).astype(int)
                h, w = depths[view].shape
                if not (1 <= u < w - 1 and 1 <= v < h - 1) or not masks[view][v, u]:
                    continue
                patch = depths[view][v - 1 : v + 2, u - 1 : u + 2]
                if not np.isfinite(patch).all() or np.std(patch) > 0.1 * np.median(
                    patch
                ):
                    continue
                z = transform(cameras[view].T, tri["point"])[2]
                if z <= 0.05 or z > 200:
                    continue
                samples[view][0].append(float(np.median(patch)))
                samples[view][1].append(float(z))
    return {v: fit_log_scale(*values) for v, values in samples.items()}


def triangulation_uncertainty(cameras, point, pixel_sigma=0.35):
    """Linearized position covariance conditional on fixed calibration.

    Does not model calibration errors or incorrect correspondences.
    """
    jacobians = []
    for camera in cameras:
        p = transform(camera.T, np.asarray(point))
        q = camera.K @ p
        if p[2] <= 0.05:
            return None
        J = (camera.K[:2] * q[2] - q[:2, None] * camera.K[2]) / q[2] ** 2
        jacobians.append(J @ camera.T[:3, :3])
    J = np.concatenate(jacobians)
    information = J.T @ J
    if np.linalg.eigvalsh(information)[0] <= 1e-12:
        return None
    return np.linalg.inv(information) * pixel_sigma**2


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    return float(
        np.asarray(values)[order][
            np.searchsorted(np.cumsum(np.asarray(weights)[order]), sum(weights) / 2)
        ]
    )


def correct_exterior_scale(cameras, depths, masks, matches, options=None):
    from m2gte.perception.scene.depth.matching import sample_depth

    options = options or {}
    minimum = int(options.get("exterior_scale_min_anchors", 4))
    sigma_px = float(options.get("exterior_scale_pixel_sigma", 0.35))
    max_std = float(options.get("exterior_scale_max_position_std_m", 2.0))
    max_relative = float(options.get("exterior_scale_max_relative_std", 0.08))
    max_log = np.log(float(options.get("exterior_scale_max_ratio", 1.6)))
    max_mad = float(options.get("exterior_scale_max_log_mad", 0.08))
    min_cells = int(options.get("exterior_scale_min_spatial_cells", 3))
    if (
        minimum < 2
        or min(sigma_px, max_std, max_relative, max_log, max_mad) <= 0
        or min_cells < 1
    ):
        raise ValueError("Invalid exterior scale calibration options")
    result = {v: np.asarray(z, dtype=float).copy() for v, z in depths.items()}
    observations = {v: [] for v in cameras if not v.startswith("V")}
    accepted, rejected = [], {}
    for index, match in enumerate(matches):
        if match.a not in observations or match.b not in observations:
            continue
        pair = [cameras[match.a], cameras[match.b]]
        point = np.asarray(match.xyz, dtype=float)
        reason = None
        if not np.isfinite(point).all():
            reason = "nonfinite_anchor"
        if reason is None:
            projections = [c.project(point[None]) for c in pair]
            error = max(
                float(np.linalg.norm(p[0][0] - uv))
                for p, uv in zip(projections, [match.ua, match.ub])
            )
            metric = [float(p[1][0]) for p in projections]
            if min(metric) <= 0.05 or max(metric) >= 200:
                reason = "invalid_metric_depth"
            elif error > options.get("exterior_scale_max_reprojection_px", 0.75):
                reason = "reprojection"
        if reason is None:
            covariance = triangulation_uncertainty(pair, point, sigma_px)
            std = (
                float(np.sqrt(np.linalg.eigvalsh(covariance)[-1]))
                if covariance is not None
                else np.inf
            )
            distance = min(float(np.linalg.norm(point - c.center)) for c in pair)
            relative = std / max(distance, 0.05)
            if std > max_std or relative > max_relative:
                reason = "triangulation_uncertainty"
        readings = []
        if reason is None:
            for view, uv, z in zip([match.a, match.b], [match.ua, match.ub], metric):
                reading, ok = sample_depth(depths[view], masks[view], uv)
                if not ok[0]:
                    reason = "invalid_or_boundary_moge_depth"
                    break
                # MoGe stores camera-Z, not radial distance. Compare metric
                # Euclidean ranges at the matched pixel to anchor absolute scale.
                moge_point = cameras[view].backproject(np.asarray(uv)[None], reading)[0]
                metric_range = float(np.linalg.norm(point - cameras[view].center))
                moge_range = float(np.linalg.norm(moge_point - cameras[view].center))
                delta = float(np.log(metric_range / moge_range))
                readings.append(
                    (
                        view,
                        np.asarray(uv),
                        float(reading[0]),
                        delta,
                        z,
                        metric_range,
                        moge_range,
                        moge_point,
                    )
                )
                if abs(delta) > max_log:
                    reason = "excessive_scale_correction"
                    break
        if reason is not None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        weight = float(
            1 / (0.01 + relative**2 + (error / max(c.K[0, 0] for c in pair)) ** 2)
        )
        accepted.append(
            dict(
                match_index=index,
                a=match.a,
                b=match.b,
                xyz=point.tolist(),
                position_std_m=std,
                relative_std=relative,
                reprojection_px=error,
            )
        )
        for (
            view,
            uv,
            reading,
            delta,
            z,
            metric_range,
            moge_range,
            moge_point,
        ) in readings:
            observations[view].append(
                dict(
                    log_ratio=delta,
                    weight=weight,
                    uv=uv.tolist(),
                    moge_z_m=reading,
                    metric_z_m=z,
                    metric_range_m=metric_range,
                    moge_range_m=moge_range,
                    triangulated_point_m=point.tolist(),
                    moge_point_m=moge_point.tolist(),
                    position_std_m=std,
                    relative_std=relative,
                )
            )
    report = dict(
        primary_depth="MoGe",
        poses_optimized=False,
        depth_shift=0.0,
        input_exterior_matches=sum(
            m.a in observations and m.b in observations for m in matches
        ),
        accepted_anchors=len(accepted),
        rejected=rejected,
        anchors=accepted,
        views={},
        uncertainty="linearized pixel noise with fixed calibration; not an absolute error guarantee",
    )
    for view, items in observations.items():
        log = np.array([r["log_ratio"] for r in items])
        weight = np.array([r["weight"] for r in items])
        status = "insufficient_anchors"
        scale = 1.0
        mad = None
        inside = np.zeros(len(items), bool)
        proposed_scale = 1.0
        if len(items) >= minimum:
            centre = weighted_median(log, weight)
            mad = 1.4826 * weighted_median(abs(log - centre), weight)
            inside = abs(log - centre) <= max(0.03, 3 * mad)
            cells = {
                tuple(np.floor(np.asarray(item["uv"]) / 64).astype(int))
                for item, ok in zip(items, inside)
                if ok
            }
            if mad > max_mad:
                status = "inconsistent_anchor_scales"
            elif inside.sum() < minimum:
                status = "insufficient_inlier_anchors"
            elif len(cells) < min_cells:
                status = "insufficient_spatial_support"
            else:
                scale = float(np.exp(weighted_median(log[inside], weight[inside])))
                status = "scale_calibrated"
        proposed_scale = scale
        if status == "scale_calibrated":
            # A relative-scale fit must also improve metric position agreement.
            # Evaluate in metres so many nearby anchors cannot silently justify
            # a correction that worsens the median metric geometry agreement.
            original = []
            adjusted = []
            for item in items:
                point = np.asarray(item["triangulated_point_m"])
                moge = np.asarray(item["moge_point_m"])
                scaled = cameras[view].center + scale * (moge - cameras[view].center)
                original.append(float(np.linalg.norm(point - moge)))
                adjusted.append(float(np.linalg.norm(point - scaled)))
            if np.median(adjusted) > np.median(original) + 1e-8:
                status = "metric_anchor_error_worsened"
                scale = 1.0
        # Apply the same scalar to EVERY finite positive depth in the map. Masks
        # remain separate; even excluded pixels cannot acquire a different scale.
        valid = np.isfinite(depths[view]) & (np.asarray(depths[view]) > 0)
        result[view][valid] *= scale
        if valid.any():
            np.testing.assert_allclose(
                result[view][valid] / np.asarray(depths[view])[valid],
                scale,
                rtol=1e-12,
                atol=1e-12,
            )
        before = [abs(np.log(r["moge_range_m"] / r["metric_range_m"])) for r in items]
        after = [
            abs(np.log(scale * r["moge_range_m"] / r["metric_range_m"])) for r in items
        ]
        xyz_before = []
        xyz_after = []
        for r in items:
            metric = np.asarray(r["triangulated_point_m"])
            moge = np.asarray(r["moge_point_m"])
            xyz_before.append(float(np.linalg.norm(moge - metric)))
            scaled = cameras[view].center + scale * (moge - cameras[view].center)
            xyz_after.append(float(np.linalg.norm(scaled - metric)))
        report["views"][view] = dict(
            status=status,
            scale=scale,
            proposed_scale=proposed_scale,
            anchors=len(items),
            inlier_anchors=int(inside.sum()),
            log_mad=float(mad) if mad is not None else None,
            spatial_cells=len(
                {tuple(np.floor(np.asarray(r["uv"]) / 64).astype(int)) for r in items}
            ),
            anchor_log_error_before=float(np.median(before)) if before else None,
            anchor_log_error_after=float(np.median(after)) if after else None,
            anchor_xyz_error_before_m=(
                float(np.median(xyz_before)) if xyz_before else None
            ),
            anchor_xyz_error_after_m=float(np.median(xyz_after)) if xyz_after else None,
            metric_anchor_range_min_max_m=(
                [
                    min(r["metric_range_m"] for r in items),
                    max(r["metric_range_m"] for r in items),
                ]
                if items
                else None
            ),
            relative_depth_preserved=True,
            observations=items,
        )
    return result, report
