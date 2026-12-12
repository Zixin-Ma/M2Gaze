"""Collect calibrated RGB correspondences and sample their depths."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from m2gte.perception.camera import transform, triangulate


@dataclass
class Correspondence:
    a: str
    b: str
    ua: np.ndarray
    ub: np.ndarray
    xyz: np.ndarray
    error: float = 0.0


def sample_depth(depth, mask, uv, check_edges=True):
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
    if check_edges:
        safe &= four.max(1) < 1.1 * four.min(1)
    u, v = (uv - p).T
    value = np.sum(
        np.nan_to_num(four)
        * np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1),
        1,
    )
    return value, safe


def collect_correspondences(images, cameras, depths, masks, options=None):
    options = options or {}
    sift = cv2.SIFT_create(
        nfeatures=options.get("max_features", 8000), contrastThreshold=0.02
    )
    features = {}
    for view in cameras:
        safe = cv2.erode(masks[view].astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
        features[view] = sift.detectAndCompute(
            cv2.cvtColor(images[view], cv2.COLOR_BGR2GRAY), safe
        )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    result = []
    pairs = {}
    for a, b in combinations(cameras, 2):
        # Masked cabin and exterior images describe separate observed domains.
        if a.startswith("V") != b.startswith("V"):
            continue
        ka, da = features[a]
        kb, db = features[b]
        if da is None or db is None or min(len(da), len(db)) < 2:
            continue
        forward = matcher.knnMatch(da, db, k=2)
        backward = matcher.knnMatch(db, da, k=2)
        reverse = {
            p[0].queryIdx: p[0].trainIdx
            for p in backward
            if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
        }
        accepted = 0
        for pair in forward:
            if len(pair) != 2:
                continue
            m, second = pair
            if (
                m.distance >= 0.8 * second.distance
                or reverse.get(m.trainIdx) != m.queryIdx
            ):
                continue
            ua = np.asarray(ka[m.queryIdx].pt)
            ub = np.asarray(kb[m.trainIdx].pt)
            za, va = sample_depth(depths[a], masks[a], ua)
            zb, vb = sample_depth(depths[b], masks[b], ub)
            if not (va[0] and vb[0]):
                continue
            tri = triangulate(
                [cameras[a], cameras[b]],
                [ua, ub],
                max_error=options.get("max_reprojection_px", 1.5),
                min_angle_deg=(
                    options.get("exterior_scale_min_angle_deg", 0.25)
                    if options.get("exterior_triangulation_scale", False)
                    and not a.startswith("V")
                    else 2.0
                ),
            )
            if tri is None:
                continue
            ta = transform(cameras[a].T, tri["point"])[2]
            tb = transform(cameras[b].T, tri["point"])[2]
            if min(ta, tb) <= 0.05 or max(ta, tb) >= 200:
                continue
            # Gross correspondence/depth failures must not pull a correction field.
            if max(abs(np.log(ta / za[0])), abs(np.log(tb / zb[0]))) > np.log(1.8):
                continue
            result.append(Correspondence(a, b, ua, ub, tri["point"], tri["error_px"]))
            accepted += 1
        pairs[a + "-" + b] = accepted
    return result, dict(
        method="mutual_RGB_SIFT_fixed_pose_triangulation",
        pairs=pairs,
        total=len(result),
    )


def split_correspondences(matches):
    """Reserve every fifth match from camera pairs with at least ten observations."""
    totals = {}
    indexes = {}
    for match in matches:
        pair = (match.a, match.b)
        totals[pair] = totals.get(pair, 0) + 1

    fit, held_out = [], []
    for match in matches:
        pair = (match.a, match.b)
        index = indexes.get(pair, 0)
        indexes[pair] = index + 1
        (held_out if totals[pair] >= 10 and index % 5 == 4 else fit).append(match)
    return fit, held_out


def collect_lk_correspondences(
    images, cameras, depths, masks, guide_depths, options=None, reserved=()
):
    """Fixed-pose projection initializes RGB tracking in exterior overlap only.

    Geometry supplies a search seed, never a correspondence measurement. RGB
    forward/backward tracking, patch correlation and triangulation must agree.
    Reserve neighbourhoods of the independent SIFT evaluation points.
    """
    options = options or {}
    names = [v for v in cameras if not v.startswith("V")]
    gray = {v: cv2.cvtColor(images[v], cv2.COLOR_BGR2GRAY) for v in names}
    safe = {
        v: cv2.erode(masks[v].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for v in names
    }
    result = []
    counts = {}
    candidates = {}
    for a, b in combinations(names, 2):
        ha, wa = gray[a].shape
        hb, wb = gray[b].shape
        ua = cv2.goodFeaturesToTrack(
            gray[a],
            maxCorners=options.get("guided_max_features", 5000),
            qualityLevel=0.01,
            minDistance=6,
            mask=safe[a].astype(np.uint8) * 255,
        )
        if ua is None:
            continue
        ua = ua.reshape(-1, 2)
        z, ok = sample_depth(guide_depths[a], masks[a], ua)
        ub, zb = cameras[b].project(cameras[a].backproject(ua, z))
        ok &= (
            (zb > 0.05)
            & (ub[:, 0] >= 8)
            & (ub[:, 0] < wb - 9)
            & (ub[:, 1] >= 8)
            & (ub[:, 1] < hb - 9)
        )
        target, valid = sample_depth(guide_depths[b], safe[b], ub)
        ok &= valid & (
            np.abs(np.log(np.maximum(zb, 0.001) / np.maximum(target, 0.001)))
            < np.log(1.8)
        )
        for m in reserved:
            if (m.a, m.b) == (a, b):
                ok &= (np.linalg.norm(ua - m.ua, axis=1) > 12) & (
                    np.linalg.norm(ub - m.ub, axis=1) > 12
                )
        ua = ua[ok].astype(np.float32).reshape(-1, 1, 2)
        seed = ub[ok].astype(np.float32).reshape(-1, 1, 2)
        candidates[a + "-" + b] = len(ua)
        if not len(ua):
            counts[a + "-" + b] = 0
            continue
        kwargs = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 0.01),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            minEigThreshold=1e-4,
        )
        ub, status, error = cv2.calcOpticalFlowPyrLK(
            gray[a], gray[b], ua, seed.copy(), **kwargs
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            gray[b], gray[a], ub, ua.copy(), **kwargs
        )
        pa = ua.reshape(-1, 2)
        pb = ub.reshape(-1, 2)
        valid = (status.ravel() > 0) & (reverse.ravel() > 0)
        valid &= np.linalg.norm(back.reshape(-1, 2) - pa, axis=1) < options.get(
            "guided_fb_px", 0.5
        )
        valid &= np.linalg.norm(pb - seed.reshape(-1, 2), axis=1) < 48
        za, va = sample_depth(depths[a], safe[a], pa)
        zb, vb = sample_depth(depths[b], safe[b], pb)
        valid &= va & vb
        accepted = 0
        for i in np.flatnonzero(valid):
            # Both patches must be textured; reject repeated/occluded structures.
            patcha = (
                cv2.getRectSubPix(gray[a], (9, 9), tuple(pa[i])).astype(float).ravel()
            )
            patchb = (
                cv2.getRectSubPix(gray[b], (9, 9), tuple(pb[i])).astype(float).ravel()
            )
            patcha -= patcha.mean()
            patchb -= patchb.mean()
            norm = np.linalg.norm(patcha) * np.linalg.norm(patchb)
            if norm < 100 or np.dot(patcha, patchb) / norm < options.get(
                "guided_ncc", 0.85
            ):
                continue
            if any(
                (m.a, m.b) == (a, b)
                and (
                    np.linalg.norm(pa[i] - m.ua) < 12
                    or np.linalg.norm(pb[i] - m.ub) < 12
                )
                for m in reserved
            ):
                continue
            tri = triangulate(
                [cameras[a], cameras[b]],
                [pa[i], pb[i]],
                max_error=0.75,
                min_angle_deg=2.0,
            )
            if tri is None:
                continue
            ta = transform(cameras[a].T, tri["point"])[2]
            tb = transform(cameras[b].T, tri["point"])[2]
            if min(ta, tb) <= 0.05 or max(ta, tb) >= 200:
                continue
            if max(abs(np.log(ta / za[i])), abs(np.log(tb / zb[i]))) > np.log(1.8):
                continue
            result.append(
                Correspondence(
                    a,
                    b,
                    pa[i].astype(float),
                    pb[i].astype(float),
                    tri["point"],
                    tri["error_px"],
                )
            )
            accepted += 1
        counts[a + "-" + b] = accepted
    return result, dict(
        method="fixed_pose_seed_RGB_LK_forward_backward_NCC_triangulation",
        candidates=candidates,
        pairs=counts,
        total=len(result),
        reserved_radius_px=12,
    )


def collect_guided_correspondences(
    images, cameras, depths, masks, guide_depths, options=None, reserved=()
):
    """Mutual SIFT matching restricted by fixed-pose epipolar geometry.

    Restrict descriptor competitors to physically possible overlap rather than
    changing poses to fit ambiguous facade textures. Depth supplies a generous
    search region; the measured RGB coordinates determine triangulated depth.
    """
    options = options or {}
    if options.get("guided_method") == "lk":
        return collect_lk_correspondences(
            images, cameras, depths, masks, guide_depths, options, reserved
        )
    from m2gte.perception.camera import rigid_inverse

    names = [v for v in cameras if not v.startswith("V")]
    sift = cv2.SIFT_create(
        nfeatures=options.get("max_features", 8000), contrastThreshold=0.02
    )
    features = {}
    for v in names:
        safe = cv2.erode(masks[v].astype(np.uint8), np.ones((15, 15), np.uint8)) * 255
        key, descriptor = sift.detectAndCompute(
            cv2.cvtColor(images[v], cv2.COLOR_BGR2GRAY), safe
        )
        if descriptor is None:
            continue
        uv = np.array([k.pt for k in key])
        _, valid = sample_depth(depths[v], masks[v], uv)
        features[v] = (uv[valid], descriptor[valid])
    result = []
    counts = {}
    for a, b in combinations(names, 2):
        if a not in features or b not in features:
            continue
        pa, da = features[a]
        pb, db = features[b]
        if min(len(pa), len(pb)) < 2:
            continue
        T = cameras[b].T @ rigid_inverse(cameras[a].T)
        x, y, z = T[:3, 3]
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        F = (
            np.linalg.inv(cameras[b].K).T
            @ cross
            @ T[:3, :3]
            @ np.linalg.inv(cameras[a].K)
        )
        lines = np.c_[pa, np.ones(len(pa))] @ F.T
        lines /= np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-12)
        za, _ = sample_depth(guide_depths[a], masks[a], pa)
        seed, positive = cameras[b].project(cameras[a].backproject(pa, za))
        # Sparse candidate matrix avoids allocating a full 8000 x 8000 matrix.
        edges = []
        for i in range(len(pa)):
            if positive[i] <= 0.05:
                continue
            epipolar = np.abs(np.c_[pb, np.ones(len(pb))] @ lines[i])
            possible = np.flatnonzero(
                (epipolar < options.get("guided_epipolar_px", 1.0))
                & (
                    np.linalg.norm(pb - seed[i], axis=1)
                    < options.get("guided_radius_px", 100.0)
                )
            )
            if not len(possible):
                continue
            distance = np.linalg.norm(db[possible] - da[i], axis=1)
            edges.extend((i, int(j), float(d)) for j, d in zip(possible, distance))
        forward = {}
        backward = {}
        for i, j, d in edges:
            forward.setdefault(i, []).append((d, j))
            backward.setdefault(j, []).append((d, i))

        def best(values):
            chosen = {}
            for i, items in values.items():
                items = sorted(items)
                # A sole geometrically plausible descriptor still needs a
                # strict absolute similarity threshold.
                limit = options.get("guided_descriptor_distance", 140.0)
                if items[0][0] < limit and (
                    len(items) == 1 or items[0][0] < 0.8 * items[1][0]
                ):
                    chosen[i] = items[0][1]
            return chosen

        f = best(forward)
        r = best(backward)
        accepted = 0
        for i, j in f.items():
            if r.get(j) != i:
                continue
            ua, ub = pa[i], pb[j]
            if any(
                (m.a, m.b) == (a, b)
                and (np.linalg.norm(ua - m.ua) < 12 or np.linalg.norm(ub - m.ub) < 12)
                for m in reserved
            ):
                continue
            tri = triangulate(
                [cameras[a], cameras[b]],
                [ua, ub],
                max_error=0.75,
                min_angle_deg=(
                    options.get("exterior_scale_min_angle_deg", 0.25)
                    if options.get("exterior_triangulation_scale", False)
                    else 2.0
                ),
            )
            if tri is None:
                continue
            za, _ = sample_depth(depths[a], masks[a], ua)
            zb, _ = sample_depth(depths[b], masks[b], ub)
            ta = transform(cameras[a].T, tri["point"])[2]
            tb = transform(cameras[b].T, tri["point"])[2]
            if min(ta, tb) <= 0.05 or max(ta, tb) >= 200:
                continue
            if max(abs(np.log(ta / za[0])), abs(np.log(tb / zb[0]))) > np.log(1.8):
                continue
            if any(
                m.a == a
                and m.b == b
                and np.linalg.norm(m.ua - ua) < 6
                and np.linalg.norm(m.ub - ub) < 6
                for m in result
            ):
                continue
            result.append(Correspondence(a, b, ua, ub, tri["point"], tri["error_px"]))
            accepted += 1
        counts[a + "-" + b] = accepted
    return result, dict(
        method="mutual_RGB_SIFT_fixed_pose_epipolar_overlap_search",
        pairs=counts,
        total=len(result),
        reserved_radius_px=12,
    )
