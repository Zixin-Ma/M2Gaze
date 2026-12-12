"""Fit per-view log-depth correction fields from calibrated correspondences."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, eye, vstack

from m2gte.perception.camera import transform
from m2gte.perception.scene.depth.matching import (
    collect_correspondences,
    collect_guided_correspondences,
    sample_depth,
    split_correspondences,
)


def _basis(uv, shape, grid):
    """Bilinear weights on the coarse log-depth grid."""
    h, w = shape
    gh, gw = grid
    pos = np.asarray(uv, float) * [(gw - 1) / (w - 1), (gh - 1) / (h - 1)]
    base = np.floor(pos).astype(int)
    base = np.clip(base, [0, 0], [gw - 2, gh - 2])
    x, y = base.T
    u, v = (pos - base).T
    indices = np.stack(
        [y * gw + x, y * gw + x + 1, (y + 1) * gw + x, (y + 1) * gw + x + 1], 1
    )
    weights = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)
    return indices, weights


def correspondence_metrics(matches, cameras, depths, masks):
    distances = []
    reprojections = []
    for match in matches:
        a, b = match.a, match.b
        za, va = sample_depth(depths[a], masks[a], match.ua, check_edges=False)
        zb, vb = sample_depth(depths[b], masks[b], match.ub, check_edges=False)
        if not (va[0] and vb[0]):
            continue
        pa = cameras[a].backproject(match.ua, za)[0]
        pb = cameras[b].backproject(match.ub, zb)[0]
        distances.append(float(np.linalg.norm(pa - pb)))
        ab = cameras[b].project(pa[None])[0][0]
        ba = cameras[a].project(pb[None])[0][0]
        reprojections.extend(
            [float(np.linalg.norm(ab - match.ub)), float(np.linalg.norm(ba - match.ua))]
        )

    def stats(values):
        return (
            dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)))
            if values
            else None
        )

    return dict(
        correspondences=len(distances),
        surface_distance_m=stats(distances),
        reprojection_px=stats(reprojections),
    )


def refine_depths(
    images,
    cameras,
    depths,
    masks,
    options=None,
    matches=None,
    *,
    max_depth_ratio=1.6,
    max_iterations=80,
):
    """Fit smooth log-depth corrections with fixed intrinsics and extrinsics."""
    options = options or {}
    original_scale_only = options.get("exterior_original_scale_only", False)
    if original_scale_only and options.get("exterior_triangulation_scale", False):
        raise ValueError(
            "Original exterior scale and additional triangulation scale are mutually exclusive"
        )
    evaluation = None
    frozen = {v: (c.K.copy(), c.T.copy()) for v, c in cameras.items()}
    if matches is None:
        matches, matching = collect_correspondences(
            images, cameras, depths, masks, options
        )
        if options.get("exterior_guided_matches", False):
            _, held_out = split_correspondences(matches)
            evaluation = [m for m in held_out if not m.a.startswith("V")]
            seed, _, _ = refine_depths(
                images,
                cameras,
                depths,
                masks,
                options,
                matches=matches,
                max_depth_ratio=max_depth_ratio,
                max_iterations=max_iterations,
            )
            guided, guided_report = collect_guided_correspondences(
                images, cameras, depths, masks, seed, options, evaluation
            )
            candidates = len(guided)
            guided = [
                g
                for g in guided
                if not any(
                    m.a == g.a
                    and m.b == g.b
                    and np.linalg.norm(m.ua - g.ua) < 2
                    and np.linalg.norm(m.ub - g.ub) < 2
                    for m in matches
                )
            ]
            guided_report["duplicates_removed"] = candidates - len(guided)
            guided_report["total"] = len(guided)
            guided_report["pairs"] = {
                pair: sum(g.a + "-" + g.b == pair for g in guided)
                for pair in guided_report["pairs"]
            }
            matches = matches + guided
            matching["guided"] = guided_report
            matching["total"] = len(matches)
    else:
        matching = dict(method="provided_RGB_correspondences", total=len(matches))
    train, holdout = split_correspondences(matches)
    before = correspondence_metrics(matches, cameras, depths, masks)
    report = dict(
        poses_optimized=False,
        matching=matching,
        before=before,
        train_correspondences=len(train),
        heldout_correspondences=len(holdout),
        views={},
    )
    counts = {v: sum(v in (m.a, m.b) for m in train) for v in cameras}
    scale_only = options.get("exterior_triangulation_scale", False)
    active = [
        v
        for v in cameras
        if counts[v] >= options.get("min_view_matches", 4)
        and (not (scale_only or original_scale_only) or v.startswith("V"))
    ]
    if original_scale_only:
        report["exterior_depth_mode"] = "original_single_scale"
        report["exterior_additional_scale_applied"] = False
        report["exterior_spatial_depth_field_applied"] = False
    grids = {
        v: (
            max(2, int(np.ceil(depths[v].shape[0] / 64))),
            max(2, int(np.ceil(depths[v].shape[1] / 64))),
        )
        for v in active
    }
    offsets = {}
    size = 0
    for v in active:
        offsets[v] = size
        size += int(np.prod(grids[v]))
    corrected = {v: np.asarray(d, float).copy() for v, d in depths.items()}
    if size:
        rows = []
        cols = []
        values = []
        targets = []
        n = 0
        for m in train:
            for view, uv in [(m.a, m.ua), (m.b, m.ub)]:
                if view not in offsets:
                    continue
                z, _ = sample_depth(depths[view], masks[view], uv)
                metric = transform(cameras[view].T, m.xyz)[2]
                ix, weight = _basis(uv.reshape(1, 2), depths[view].shape, grids[view])
                rows.extend([n] * 4)
                cols.extend((ix[0] + offsets[view]).tolist())
                values.extend((weight[0] / 0.035).tolist())
                targets.append(float(np.log(metric / z[0]) / 0.035))
                n += 1
        anchor = coo_matrix((values, (rows, cols)), shape=(n, size)).tocsr()
        # Weak MoGe prior and correction smoothness; no RGB/depth boundary smoothing.
        rows = []
        cols = []
        values = []
        n = 0
        for v in active:
            gh, gw = grids[v]
            h, w = depths[v].shape
            for y in range(gh):
                for x in range(gw):
                    for dy, dx in [(0, 1), (1, 0)]:
                        yy, xx = y + dy, x + dx
                        if yy >= gh or xx >= gw:
                            continue
                        p = np.rint(
                            [x * (w - 1) / (gw - 1), y * (h - 1) / (gh - 1)]
                        ).astype(int)
                        q = np.rint(
                            [xx * (w - 1) / (gw - 1), yy * (h - 1) / (gh - 1)]
                        ).astype(int)
                        if not (masks[v][p[1], p[0]] and masks[v][q[1], q[0]]):
                            continue
                        color = (
                            np.linalg.norm(
                                images[v][p[1], p[0]].astype(float)
                                - images[v][q[1], q[0]]
                            )
                            / 70
                        )
                        depth = (
                            abs(np.log(depths[v][p[1], p[0]] / depths[v][q[1], q[0]]))
                            / 0.15
                        )
                        weight = 3 * np.exp(-0.5 * (color * color + depth * depth))
                        if not np.isfinite(weight) or weight < 0.02:
                            continue
                        rows.extend([n, n])
                        cols.extend(
                            [offsets[v] + y * gw + x, offsets[v] + yy * gw + xx]
                        )
                        values.extend([weight, -weight])
                        n += 1
        smooth = coo_matrix((values, (rows, cols)), shape=(n, size)).tocsr()
        prior = eye(size, format="csr") * options.get("prior_weight", 1.5)
        A = vstack([anchor, prior, smooth], format="csr")
        b = np.r_[targets, np.zeros(size + n)]
        result = least_squares(
            lambda x: A @ x - b,
            np.zeros(size),
            jac=lambda x: A,
            bounds=(-np.log(max_depth_ratio), np.log(max_depth_ratio)),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=max_iterations,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
        report["solver"] = dict(
            success=bool(result.success),
            iterations=int(result.nfev),
            cost=float(result.cost),
        )
        for v in active:
            h, w = depths[v].shape
            yy, xx = np.mgrid[:h, :w]
            ix, weight = _basis(np.c_[xx.ravel(), yy.ravel()], (h, w), grids[v])
            field = np.sum(result.x[offsets[v] + ix] * weight, axis=1).reshape(h, w)
            corrected[v][masks[v]] *= np.exp(field[masks[v]])
    if scale_only:
        from m2gte.perception.scene.depth.calibration import correct_exterior_scale

        exterior_depth, scale_report = correct_exterior_scale(
            cameras, depths, masks, train, options
        )
        for v in cameras:
            if not v.startswith("V"):
                corrected[v] = exterior_depth[v]
        report["exterior_scale"] = scale_report
    for v in cameras:
        np.testing.assert_array_equal(cameras[v].K, frozen[v][0])
        np.testing.assert_array_equal(cameras[v].T, frozen[v][1])
        corrected[v][~masks[v]] = np.nan
        valid = masks[v] & np.isfinite(depths[v])
        ratio = corrected[v][valid] / depths[v][valid]
        report["views"][v] = dict(
            matches=counts[v],
            status="refined" if v in active else "insufficient_correspondences",
            median_depth_ratio=float(np.median(ratio)) if len(ratio) else None,
            ratio_p05_p95=(
                np.percentile(ratio, [5, 95]).tolist() if len(ratio) else None
            ),
        )
        if scale_only and not v.startswith("V"):
            report["views"][v].update(
                status=scale_report["views"][v]["status"],
                scale=scale_report["views"][v]["scale"],
                relative_depth_preserved=True,
            )
        if original_scale_only and not v.startswith("V"):
            np.testing.assert_array_equal(
                corrected[v][valid], np.asarray(depths[v])[valid]
            )
            report["views"][v].update(
                status="original_scale_only",
                relative_depth_preserved=True,
                additional_scale=1.0,
                spatial_correction_applied=False,
            )
    report["after"] = correspondence_metrics(matches, cameras, corrected, masks)
    report["heldout_before"] = correspondence_metrics(holdout, cameras, depths, masks)
    report["heldout_after"] = correspondence_metrics(holdout, cameras, corrected, masks)
    if evaluation is not None:
        report["exterior_reserved_sift_evaluation"] = dict(
            before=correspondence_metrics(evaluation, cameras, depths, masks),
            after=correspondence_metrics(evaluation, cameras, corrected, masks),
            neighbourhood_exclusion_px=12,
        )
    report["domains"] = {}
    for domain, cabin in [("cabin", True), ("exterior", False)]:
        selected = [m for m in matches if m.a.startswith("V") == cabin]
        unseen = [m for m in holdout if m.a.startswith("V") == cabin]
        report["domains"][domain] = dict(
            before=correspondence_metrics(selected, cameras, depths, masks),
            after=correspondence_metrics(selected, cameras, corrected, masks),
            heldout_before=correspondence_metrics(unseen, cameras, depths, masks),
            heldout_after=correspondence_metrics(unseen, cameras, corrected, masks),
        )
    return corrected, report, matches
