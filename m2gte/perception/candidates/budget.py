"""Cap candidate counts by proportional layer and angular stratification."""

from time import perf_counter

import numpy as np

from m2gte.perception.candidates.coordinates import gaze_rotation
from m2gte.perception.candidates.rays import unique_rays


def proportional_quotas(counts, total):
    counts = np.asarray(counts, np.int64)
    if counts.ndim != 1 or (counts < 0).any() or not 0 <= total <= counts.sum():
        raise ValueError("Invalid proportional budget")
    if not counts.sum():
        return np.zeros_like(counts)
    raw = counts * (float(total) / counts.sum())
    quota = np.floor(raw).astype(np.int64)
    eligible = np.flatnonzero(quota < counts)
    order = eligible[np.argsort(-(raw[eligible] - quota[eligible]), kind="stable")]
    quota[order[: int(total - quota.sum())]] += 1
    assert quota.sum() == total and (quota <= counts).all()
    assert np.max(np.abs(quota - raw), initial=0) < 1 + 1e-10
    return quota


def select_candidates(
    points,
    face,
    layers,
    origin,
    directions,
    options,
    half_angle_deg=20.0,
):
    start = perf_counter()
    points = np.asarray(points, np.float64)
    face = np.asarray(face, bool)
    layers = np.asarray(layers, int)
    n = len(points)
    cap = options["max_candidates"]
    if type(cap) != int or not 1 <= cap <= 2048:
        raise ValueError("The candidate cap must be between 1 and 2048")
    if (
        points.shape != (n, 3)
        or len(face) != n
        or len(layers) != n
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid first-hit geometry")
    report = dict(
        cap=cap,
        before=n,
        after=min(n, cap),
        before_face=int(face.sum()),
        after_face=int(face.sum()),
        annotation_inputs_used=False,
        view_quality_weighting=False,
        face_priority=False,
        minimum_quota=0,
        seed=options["seed"],
    )
    if n <= cap:
        report.update(active=False, retention_ratio=1.0, seconds=perf_counter() - start)
        return np.arange(n), report
    width = float(options["radial_bin_deg"])
    az_bins = int(options["azimuth_bins"])
    if width <= 0 or az_bins < 1:
        raise ValueError("Invalid angular bins")
    delta = points - np.asarray(origin)
    distance = np.linalg.norm(delta, axis=1)
    if (distance <= 0).any():
        raise ValueError("Candidate at gaze origin")
    unit = delta / distance[:, None]
    _, axes = gaze_rotation(unique_rays(np.asarray(directions)))
    similarity = unit @ axes.T
    owner = similarity.argmax(1)
    theta = np.rad2deg(np.arccos(np.clip(similarity.max(1), -1, 1)))
    radial = np.minimum(
        int(np.ceil(half_angle_deg / width)) - 1, np.floor(theta / width).astype(int)
    )
    phi = np.zeros(n)
    for j, axis in enumerate(axes):
        basis, _ = gaze_rotation(axis[None])
        rows = owner == j
        phi[rows] = np.mod(
            np.arctan2(unit[rows] @ basis[1], unit[rows] @ basis[0]), 2 * np.pi
        )
    azimuth = np.minimum(az_bins - 1, np.floor(phi / (2 * np.pi) * az_bins).astype(int))
    kinds, kind_ids, kind_counts = np.unique(
        np.c_[face.astype(int), layers], axis=0, return_inverse=True, return_counts=True
    )
    kind_quotas = proportional_quotas(kind_counts, cap)
    rng = np.random.default_rng(options["seed"])
    selected = []
    classes = []
    strata = []
    for j, (kind, count, quota) in enumerate(zip(kinds, kind_counts, kind_quotas)):
        pool = np.flatnonzero(kind_ids == j)
        labels, inverse, counts = np.unique(
            np.c_[owner[pool], radial[pool], azimuth[pool]],
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        quotas = proportional_quotas(counts, int(quota))
        order = np.argsort(inverse, kind="stable")
        offsets = np.r_[0, np.cumsum(counts)]
        classes.append(
            dict(
                face=bool(kind[0]),
                layer=int(kind[1]),
                before=int(count),
                after=int(quota),
                ideal_after=float(count * cap / n),
            )
        )
        for k, (label, size, take) in enumerate(zip(labels, counts, quotas)):
            rows = pool[order[offsets[k] : offsets[k + 1]]]
            if take == size:
                chosen = rows
            elif not take:
                chosen = np.empty(0, int)
            else:
                # No spatial score: sample uniformly without replacement.
                # Canonical coordinates keep the selected set order invariant.
                canonical = np.lexsort(
                    (points[rows, 2], points[rows, 1], points[rows, 0])
                )
                chosen = rows[
                    canonical[rng.choice(len(rows), int(take), replace=False)]
                ]
            selected.extend(chosen.tolist())
            strata.append(
                dict(
                    face=bool(kind[0]),
                    layer=int(kind[1]),
                    axis=int(label[0]),
                    radial_bin=int(label[1]),
                    azimuth_bin=int(label[2]),
                    before=int(size),
                    after=int(take),
                    ideal_after=float(size * quota / count),
                )
            )
    selected = np.sort(np.asarray(selected, np.int64))
    assert len(selected) == cap and len(np.unique(selected)) == cap
    report.update(
        active=True,
        after_face=int(face[selected].sum()),
        retention_ratio=cap / n,
        classes=classes,
        strata=strata,
        seconds=perf_counter() - start,
        allocation="count proportional; largest-remainder rounding; zero quotas allowed",
        sampling="uniform without replacement per angular stratum; fixed seed",
        Gaussian_reweighting=False,
        protected_axis_points=False,
    )
    return selected, report
