"""Segment window apertures and visible foreground faces with SAM 2.1."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from m2gte.perception.backbones import load_sam_predictor, read_image
from m2gte.perception.scene.masks.policy import CABIN, polygon_mask
from m2gte.perception.data import atomic_json, frames

PROMPTS = {
    "V1": [
        dict(
            name="front_left_person",
            box=[0, 0, 284, 360],
            positive=[[100, 230], [113, 312]],
            negative=[],
        ),
        dict(
            name="front_right_person",
            box=[342, 0, 640, 360],
            positive=[[483, 105], [475, 231]],
            negative=[],
        ),
        dict(
            name="rear_left_person",
            box=[218, 0, 332, 292],
            positive=[[266, 204]],
            negative=[],
        ),
        dict(
            name="rear_right_person",
            box=[318, 0, 425, 300],
            positive=[[376, 200]],
            negative=[],
        ),
        dict(
            name="left_front_seat",
            box=[142, 89, 284, 343],
            positive=[[195, 116], [255, 252]],
            negative=[[285, 140]],
        ),
        dict(
            name="right_front_seat",
            box=[350, 88, 504, 342],
            positive=[[426, 113], [390, 282]],
            negative=[[327, 170]],
        ),
    ],
    "V2": [
        dict(
            name="rear_left_person",
            box=[0, 0, 310, 360],
            positive=[[147, 214], [175, 289]],
            negative=[],
        ),
        dict(
            name="rear_right_person",
            box=[330, 0, 640, 360],
            positive=[[450, 210], [474, 289]],
            negative=[],
        ),
        dict(
            name="rear_bench",
            box=[0, 182, 640, 360],
            positive=[[320, 240]],
            negative=[[315, 160]],
        ),
    ],
    "V3": [
        dict(
            name="rear_left_person",
            box=[0, 0, 90, 360],
            positive=[[22, 120], [15, 200]],
            negative=[[73, 84]],
        ),
        dict(
            name="rear_right_person",
            box=[540, 0, 640, 360],
            positive=[[610, 125], [605, 220]],
            negative=[[539, 80]],
        ),
        dict(
            name="left_headrest",
            box=[83, 72, 227, 160],
            positive=[[160, 110]],
            negative=[[150, 65]],
        ),
        dict(
            name="left_seat",
            box=[66, 140, 288, 339],
            positive=[[160, 230]],
            negative=[[304, 200]],
        ),
        dict(
            name="right_headrest",
            box=[417, 75, 529, 158],
            positive=[[469, 115]],
            negative=[[457, 72]],
        ),
        dict(
            name="right_seat",
            box=[356, 142, 557, 338],
            positive=[[466, 244]],
            negative=[[326, 210]],
        ),
        dict(
            name="front_left_head",
            box=[156, 42, 242, 127],
            positive=[[184, 76]],
            negative=[[226, 91]],
        ),
        dict(
            name="front_right_head",
            box=[359, 108, 433, 193],
            positive=[[405, 149]],
            negative=[[369, 125]],
        ),
    ],
    "V4": [
        dict(
            name="driver",
            box=[0, 175, 291, 360],
            positive=[[53, 215], [222, 256]],
            negative=[[54, 153], [221, 164]],
        ),
        dict(
            name="right_foreground",
            box=[591, 270, 640, 360],
            positive=[[631, 341]],
            negative=[[627, 240]],
        ),
    ],
}


def write_window_masks(config, weights, device, *, threads=4):
    """Mask cabin apertures while retaining faces and opaque foreground."""
    from face_alignment.detection.sfd.sfd_detector import SFDDetector

    cv2.setNumThreads(threads)
    spec = json.loads(
        Path(config["scene"]["window_polygons"]).read_text(encoding="utf-8")
    )
    prompts = PROMPTS
    predictor = load_sam_predictor(weights, device)
    detector = SFDDetector(device)
    output = Path(config["scene"]["window_mask_root"])
    output.mkdir(parents=True, exist_ok=True)
    fixed_polygons = {}
    device_type = torch.device(device).type
    with torch.inference_mode(), torch.autocast(
        device_type,
        dtype=torch.bfloat16,
        enabled=device_type == "cuda",
    ):
        for frame in frames(config):
            folder = output / frame.key
            metadata_path = folder / "mask_metadata.json"
            previous = (
                json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            )
            if metadata_path.exists() and all(
                (folder / (v + suffix + ".png")).exists()
                for v in CABIN
                for suffix in ["", "_faces", "_foreground"]
            ):
                print(json.dumps(dict(frame=frame.key, status="reused")), flush=True)
                continue
            stats = dict(previous.get("views", {}))
            for view in CABIN:
                image = read_image(frame.images[view])
                h, w = image.shape[:2]
                factors = np.array([w / 640, h / 360])
                predictor.set_image(image[..., ::-1].copy())
                foreground = np.zeros((h, w), bool)
                detected_faces = np.zeros((h, w), bool)
                object_stats = []
                image_prompts = list(prompts[view])
                # Supplement camera-layout foreground prompts with actual RGB face detections.
                # Keep only the known cabin head zones, excluding exterior pedestrians.
                small = cv2.resize(image, (960, 540))
                with torch.autocast(device_type, enabled=False):
                    detections = detector.detect_from_image(small[..., ::-1].copy())
                for j, bbox in enumerate(detections):
                    b = np.asarray(bbox[:4]) * [
                        640 / 960,
                        360 / 540,
                        640 / 960,
                        360 / 540,
                    ]
                    cx, cy = (b[:2] + b[2:]) / 2
                    width = b[2] - b[0]
                    interior_zone = (
                        (
                            view == "V1"
                            and width >= 15
                            and cy > 65
                            and (cx < 270 or cx > 350 or (230 < cx < 415 and cy < 195))
                        )
                        or (
                            view == "V2"
                            and width >= 20
                            and cy > 90
                            and (cx < 270 or cx > 355)
                        )
                        or (
                            view == "V3"
                            and (
                                cx < 95
                                or cx > 540
                                or (140 < cx < 260 and 45 < cy < 170)
                                or (360 < cx < 445 and 95 < cy < 205)
                            )
                        )
                    )
                    if not interior_zone:
                        continue
                    size = b[2:] - b[:2]
                    lo = np.maximum([0, 0], b[:2] - size * [0.12, 0.3])
                    hi = np.minimum([640, 360], b[2:] + size * [0.12, 0.05])
                    image_prompts.append(
                        dict(
                            name=f"RGB_detected_face_{j}",
                            box=np.r_[lo, hi].tolist(),
                            positive=[[float(cx), float(cy)]],
                            negative=[],
                        )
                    )
                for prompt in image_prompts:
                    positives, negatives = prompt["positive"], prompt.get(
                        "negative", []
                    )
                    points = np.asarray(positives + negatives) * factors
                    box = np.asarray(prompt["box"]) * np.tile(factors, 2)
                    mask, score, _ = predictor.predict(
                        point_coords=points,
                        point_labels=np.r_[
                            np.ones(len(positives)), np.zeros(len(negatives))
                        ],
                        box=box,
                        multimask_output=False,
                    )
                    mask = mask[0].astype(bool)
                    # Keep uncertain foreground rather than erase a person/seat.
                    foreground |= mask
                    if prompt["name"].startswith("RGB_detected_face_"):
                        detected_faces |= mask
                    object_stats.append(
                        dict(
                            name=prompt["name"],
                            score=float(score[0]),
                            pixels=int(mask.sum()),
                            box_ref_px=prompt["box"],
                            positive_points_ref_px=positives,
                        )
                    )
                key = (view, w, h)
                if key not in fixed_polygons:
                    aperture = polygon_mask(
                        spec["polygons"][view], w, h, spec["reference_size"]
                    )
                    fixed = polygon_mask(
                        spec.get("opaque_keep_polygons", {}).get(view, []),
                        w,
                        h,
                        spec["reference_size"],
                    )
                    fixed_polygons[key] = (aperture, fixed)
                else:
                    aperture, fixed = fixed_polygons[key]
                foreground |= fixed
                # A one-pixel guard at inference resolution protects opaque silhouettes.
                foreground = cv2.dilate(
                    foreground.astype(np.uint8), np.ones((7, 7), np.uint8)
                ).astype(bool)
                excluded = aperture & ~foreground
                if (excluded & foreground).any():
                    raise AssertionError(
                        "A protected opaque surface entered the window mask"
                    )
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(folder / (view + ".png")), excluded.astype(np.uint8) * 255
                )
                cv2.imwrite(
                    str(folder / (view + "_foreground.png")),
                    foreground.astype(np.uint8) * 255,
                )
                cv2.imwrite(
                    str(folder / (view + "_faces.png")),
                    detected_faces.astype(np.uint8) * 255,
                )
                stats[view] = dict(
                    objects=object_stats,
                    excluded_pixels=int(excluded.sum()),
                    protected_foreground_pixels=int(foreground.sum()),
                    protected_foreground_erased_pixels=0,
                    detected_face_pixels=int(detected_faces.sum()),
                    rgb_sha256=hashlib.sha256(
                        frame.images[view].read_bytes()
                    ).hexdigest(),
                )
            # Save a preview of the masks for the initial frame.
            panels = []
            if frame.key.rsplit("/", 1)[-1] != "000001":
                atomic_json(
                    metadata_path,
                    dict(
                        frame=frame.key,
                        annotation_inputs_used=False,
                        prompts=prompts,
                        views=stats,
                    ),
                )
                print(frame.key, flush=True)
                continue
            for view in CABIN:
                if not (folder / (view + ".png")).exists():
                    continue
                image = read_image(frame.images[view])
                excluded = cv2.imread(str(folder / (view + ".png")), 0) > 0
                overlay = image.copy()
                overlay[excluded] = (
                    0.35 * overlay[excluded] + 0.65 * np.array([0, 0, 255])
                ).astype(np.uint8)
                masked = image.copy()
                masked[excluded] = 0
                panels.append(
                    np.concatenate(
                        [
                            cv2.resize(image, (640, 360)),
                            cv2.resize(overlay, (640, 360)),
                            cv2.resize(masked, (640, 360)),
                        ],
                        1,
                    )
                )
            cv2.imwrite(str(folder / "mask_qa.jpg"), np.concatenate(panels, 0))
            atomic_json(
                folder / "mask_metadata.json",
                dict(
                    frame=frame.key,
                    annotation_inputs_used=False,
                    method="SAM2.1 tiny RGB prompted foreground + aperture intersection",
                    prompts=prompts,
                    views=stats,
                ),
            )
            print(json.dumps(dict(frame=frame.key, output=str(folder))), flush=True)
