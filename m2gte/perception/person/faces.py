"""Detect facial landmarks, estimate monocular pose and associate faces across cameras."""

import hashlib
import importlib.util
import inspect
from pathlib import Path

import cv2
import numpy as np

from m2gte.perception.camera import rigid_inverse, transform, triangulate


def face_template(root):
    return root / "data/face_model.txt"


def source_hash(repo):
    root = Path(repo) / "unigaze"
    names = [
        "predict_gaze_video.py",
        "gazelib/gaze/normalize.py",
        "gazelib/label_transform.py",
        "data/face_model.txt",
    ]
    return {
        name: hashlib.sha256(
            (
                face_template(root) if name == "data/face_model.txt" else root / name
            ).read_bytes()
        ).hexdigest()
        for name in names
    }


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfficialNormalizer:
    def __init__(self, repo, max_head_angle_deg=80.0):
        self.max_head_angle_deg = max_head_angle_deg
        root = Path(repo) / "unigaze"
        self.normalizer = load_module(
            root / "gazelib/gaze/normalize.py", "m2gte_upstream_normalize"
        )
        self.transforms = load_module(
            root / "gazelib/label_transform.py", "m2gte_upstream_labels"
        )
        self.face_model = np.loadtxt(face_template(root))

    def prepare(self, image, camera, landmarks):
        """Official six-point PnP + hR[:,0] normalization, with calibrated K.

        Image and detected points are undistorted. Cropping uses the official
        2x landmark bounds; its offset is applied to K, rather than inventing K.
        Generic template / PnP coordinates are millimetres, converted once to m.
        """
        lm = np.asarray(landmarks, np.float64)
        if lm.shape != (68, 2) or not np.isfinite(lm).all():
            raise FacePreprocessingError("invalid_detected_landmarks")
        low, high = lm.min(0).astype(int), lm.max(0).astype(int)
        center = (low + high) // 2
        size = high - low
        lo = np.maximum(0, center - size)
        hi = np.minimum([image.shape[1], image.shape[0]], center + size)
        x, y = lo
        if (hi <= lo).any():
            raise FacePreprocessingError("empty_detected_face")
        cropped = image[y : hi[1], x : hi[0]]
        local_lm = lm - lo
        K = camera.K.copy()
        K[:2, 2] -= lo
        xyz = self.face_model[[20, 23, 26, 29, 15, 19]].reshape(6, 1, 3)
        uv = local_lm[[36, 39, 42, 45, 31, 35]].reshape(6, 1, 2)
        try:
            hr, ht = self.normalizer.estimateHeadPose(uv, xyz, K, np.zeros(5))
            hR = cv2.Rodrigues(hr)[0]
            fc, eye_nose = self.transforms.get_face_center_by_nose(
                hR, ht, self.face_model
            )
            if not np.isfinite(fc).all() or fc[2, 0] <= 0:
                raise FacePreprocessingError("invalid_pnp_depth")
            patch, R, hRn, _, warped, W = self.normalizer.normalize(
                cropped, local_lm, 960, 600, (224, 224), fc, hr, ht, K, gc=None
            )
        except cv2.error as error:
            raise FacePreprocessingError("pnp_or_warp_failure") from error
        if not np.isfinite(R).all():
            raise FacePreprocessingError("invalid_normalization_rotation")
        # The head-angle threshold is optional; geometric validity is checked above.
        if self.max_head_angle_deg is not None:
            head_angles = np.array(
                [np.arcsin(np.clip(hRn[1, 2], -1, 1)), np.arctan2(hRn[0, 2], hRn[2, 2])]
            )
            if np.linalg.norm(head_angles) > np.deg2rad(self.max_head_angle_deg):
                reason = (
                    "official_head_angle_above_80deg"
                    if self.max_head_angle_deg == 80.0
                    else "official_head_angle_above_limit"
                )
                raise FacePreprocessingError(reason)
        predicted_uv = cv2.projectPoints(xyz, hr, ht, K, np.zeros(5))[0]
        error = float(
            np.linalg.norm(
                predicted_uv.reshape(-1, 2) - uv.reshape(-1, 2), axis=-1
            ).mean()
        )
        origin_camera = eye_nose[:, :4].mean(axis=1) / 1000.0
        eye_mid_uv = lm[[36, 39, 42, 45]].mean(0)
        span = float(np.linalg.norm(lm[[42, 45]].mean(0) - lm[[36, 39]].mean(0)))
        return dict(
            crop=patch,
            R=R,
            W=W,
            crop_offset=lo,
            local_K=K,
            local_landmarks=local_lm,
            head_rotation=hr,
            head_translation_mm=ht,
            face_center_mm=fc,
            origin=transform(rigid_inverse(camera.T), origin_camera),
            eye_mid_uv=eye_mid_uv,
            box=np.r_[low, high].astype(float),
            landmarks=lm,
            quality=np.array([0.0, np.log1p(span), patch.mean() / 255], np.float32),
            reprojection_error_px=error,
        )


class SFDDetector:
    def __init__(self, device="cpu", scale=0.5):
        import face_alignment

        kwargs = dict(device=device, flip_input=False, face_detector="sfd")
        if "compile" in inspect.signature(face_alignment.FaceAlignment).parameters:
            kwargs["compile"] = False
        self.model = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, **kwargs
        )
        self.scale = scale

    def detect(self, image):
        # No detected_faces argument: SFD really executes on RGB pixels.
        small = cv2.resize(
            image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
        )
        found = self.model.get_landmarks_from_image(
            cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        )
        return (
            []
            if found is None
            else sorted(
                [np.asarray(lm, np.float64) / self.scale for lm in found],
                key=lambda lm: float(lm[:, 0].mean()),
            )
        )


def associate_faces(nodes, cameras):
    """Target-free cross-view association using camera geometry only.

    Pair triangulation and independent PnP positions gate associations. Every
    cluster holds at most one face per camera; all cross-pairs must agree.
    """
    links = {}
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            if a["view"] == b["view"]:
                continue
            tri = triangulate(
                [cameras[a["view"]], cameras[b["view"]]],
                [a["eye_mid_uv"], b["eye_mid_uv"]],
                max_error=8.0,
            )
            if tri is None:
                continue
            dist = max(
                np.linalg.norm(tri["point"] - a["origin"]),
                np.linalg.norm(tri["point"] - b["origin"]),
            )
            if dist <= 0.45:
                links[i, j] = tri["error_px"] + 10 * dist
    clusters = [{i} for i in range(len(nodes))]
    for (a, b), _ in sorted(links.items(), key=lambda item: item[1]):
        ca = next(c for c in clusters if a in c)
        cb = next(c for c in clusters if b in c)
        if ca is cb or {nodes[i]["view"] for i in ca} & {nodes[i]["view"] for i in cb}:
            continue
        if all(tuple(sorted((i, j))) in links for i in ca for j in cb):
            ca.update(cb)
            clusters.remove(cb)
    result = []
    for cluster in clusters:
        indices = sorted(cluster)
        members = [nodes[i] for i in indices]
        origin = np.median([n["origin"] for n in members], axis=0)
        if len(members) > 1:
            tri = triangulate(
                [cameras[n["view"]] for n in members],
                [n["eye_mid_uv"] for n in members],
                max_error=8.0,
            )
            if tri:
                origin = tri["point"]
        result.append(dict(indices=indices, origin=origin))
    return result


class FacePreprocessingError(ValueError):
    """An explicit quality-gate rejection, not an inference/runtime failure."""
