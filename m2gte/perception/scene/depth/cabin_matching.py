"""Find plane-guided multi-view RGB correspondences with LoFTR."""

import copy
import time
from itertools import combinations

import cv2
import numpy as np
import torch

from m2gte.perception.camera import rigid_inverse, transform, triangulate
from m2gte.perception.scene.depth.matching import sample_depth

PLANES = [0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 2.6, 4.0, 6.0]


def matcher(options):
    from kornia.feature import LoFTR
    from kornia.feature.loftr.loftr import default_cfg

    conf = copy.deepcopy(default_cfg)
    conf["coarse"]["temp_bug_fix"] = True
    model = LoFTR(pretrained=None, config=conf)
    model.load_state_dict(
        torch.load(options["weights"], map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    )
    return model.eval().to(options.get("device", "cuda"))


def skew(t):
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])


def apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2, None]


def prepare(s):
    mask = s["mask"] & ~s["people"] & ~s["face"]
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (cv2.cvtColor(s["rgb"], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, mask)


def collect(model, data):
    prepared = {v: prepare(s) for v, s in data.items()}
    allanchors = []
    stats = []
    for a, b in combinations(data, 2):
        start = time.perf_counter()
        ca, cb = (data[a]["camera"], data[b]["camera"])
        T = cb.T @ rigid_inverse(ca.T)
        F = np.linalg.inv(cb.K).T @ skew(T[:3, 3]) @ T[:3, :3] @ np.linalg.inv(ca.K)
        ga, ma = prepared[a]
        gb, mb = prepared[b]
        h, w = mb.shape
        yy, xx = np.mgrid[:h, :w]
        targetuv = np.c_[xx.ravel(), yy.ravel()]
        anchors = []
        passes = []
        for plane in PLANES:
            H = (
                cb.K
                @ (T[:3, :3] + np.outer(T[:3, 3], [0.0, 0.0, 1.0]) / plane)
                @ np.linalg.inv(ca.K)
            )
            if abs(np.linalg.det(H)) < 1e-09:
                continue
            sourceuv = apply(np.linalg.inv(H), targetuv)
            source3 = (
                np.c_[sourceuv, np.ones(len(sourceuv))] @ np.linalg.inv(ca.K).T * plane
            )
            positive = (source3 @ T[:3, :3].T + T[:3, 3])[:, 2] > 0.05
            warpedmask = (
                cv2.warpPerspective(
                    ma.astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST
                )
                > 0
            )
            overlap = warpedmask & mb & positive.reshape(h, w)
            ys, xs = np.nonzero(overlap)
            if len(xs) < 800:
                continue
            x0 = max(0, int(xs.min()) - 8)
            y0 = max(0, int(ys.min()) - 8)
            x1 = min(w, int(xs.max()) + 9)
            y1 = min(h, int(ys.max()) + 9)
            if min(x1 - x0, y1 - y0) < 32:
                continue
            warped = cv2.warpPerspective(ga, H, (w, h))
            scale = min(640 / (x1 - x0), 480 / (y1 - y0), 2.0)
            ww = max(32, int((x1 - x0) * scale) // 8 * 8)
            hh = max(32, int((y1 - y0) * scale) // 8 * 8)
            sc = np.array([ww / (x1 - x0), hh / (y1 - y0)])
            origin = np.array([x0, y0])
            batch = {}
            crops = [
                (
                    warped[y0:y1, x0:x1],
                    (warpedmask & positive.reshape(h, w))[y0:y1, x0:x1],
                ),
                (gb[y0:y1, x0:x1], mb[y0:y1, x0:x1]),
            ]
            for i, (g, m) in enumerate(crops):
                g = cv2.resize(g, (ww, hh))
                m = cv2.resize(
                    m.astype(np.float32), (ww, hh), interpolation=cv2.INTER_NEAREST
                )
                batch["image" + str(i)] = torch.from_numpy(g)[None, None].to(
                    next(model.parameters()).device
                )
                batch["mask" + str(i)] = torch.from_numpy(m)[None].to(
                    next(model.parameters()).device
                )
            with torch.inference_mode():
                o = model(batch)
            warpeduv = (o["keypoints0"].cpu().numpy() + 0.5) / sc - 0.5 + origin
            pa = apply(np.linalg.inv(H), warpeduv)
            pb = (o["keypoints1"].cpu().numpy() + 0.5) / sc - 0.5 + origin
            cc = o["confidence"].cpu().numpy()
            n = 0
            for ua, ub, confidence in zip(pa, pb, cc):
                if confidence < 0.3 or not np.isfinite(ua).all():
                    continue
                ia = np.rint(ua).astype(int)
                ib = np.rint(ub).astype(int)
                if not (
                    0 <= ia[0] < w
                    and 0 <= ia[1] < h
                    and (0 <= ib[0] < w)
                    and (0 <= ib[1] < h)
                ):
                    continue
                if not (ma[ia[1], ia[0]] and mb[ib[1], ib[0]]):
                    continue
                ha = np.r_[ua, 1]
                hb = np.r_[ub, 1]
                l = F @ ha
                ll = F.T @ hb
                ep = abs(hb @ l) / max(np.sqrt(l[:2] @ l[:2] + ll[:2] @ ll[:2]), 1e-12)
                if ep > 0.8:
                    continue
                tri = triangulate([ca, cb], [ua, ub], max_error=1.0, min_angle_deg=3.0)
                if tri is None:
                    continue
                xyz = tri["point"]
                za = transform(ca.T, xyz)[2]
                zb = transform(cb.T, xyz)[2]
                if min(za, zb) <= 0.08 or max(za, zb) >= 8.0:
                    continue
                if not all(
                    (
                        sample_depth(
                            data[v]["depth"], prepared[v][1], uv, check_edges=False
                        )[1][0]
                        for v, uv in [(a, ua), (b, ub)]
                    )
                ):
                    continue
                anchors.append(
                    dict(
                        a=a,
                        b=b,
                        ua=ua.tolist(),
                        ub=ub.tolist(),
                        xyz=xyz.tolist(),
                        error_px=tri["error_px"],
                        confidence=float(confidence),
                        epipolar_error_px=float(ep),
                        plane_m=plane,
                    )
                )
                n += 1
            passes.append(
                dict(
                    plane_m=plane,
                    overlap_pixels=len(xs),
                    crop=[x0, y0, x1, y1],
                    source_crop=None,
                    raw=len(pa),
                    accepted=n,
                )
            )
        unique = []
        for m in sorted(anchors, key=lambda x: -x["confidence"]):
            if any(
                (
                    np.linalg.norm(np.array(m["ua"]) - p["ua"]) < 4
                    or np.linalg.norm(np.array(m["ub"]) - p["ub"]) < 4
                    for p in unique
                )
            ):
                continue
            unique.append(m)
        allanchors += unique
        stats.append(
            dict(
                pair=a + "-" + b,
                passes=passes,
                accepted=len(unique),
                seconds=time.perf_counter() - start,
            )
        )
        print(a, b, "passes", len(passes), "anchors", len(unique), flush=True)
    return (allanchors, stats)
