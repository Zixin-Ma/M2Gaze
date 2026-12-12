"""Exclude people from the static cabin initialization with SAM 2.1."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from m2gte.perception.backbones import load_sam_predictor, read_image
from m2gte.perception.scene.masks.policy import CABIN
from m2gte.perception.data import atomic_json, frames


def write_person_masks(config, weights, device):
    """Exclude people from the first synchronized frame of each capture."""
    options = config["cabin_warmup"]
    cfg = dict(config, frame_keys=options["frame_keys"])
    prompts = json.loads(
        (
            Path(cfg["scene"]["window_mask_root"])
            / cfg["frame_keys"][0]
            / "mask_metadata.json"
        ).read_text()
    )["prompts"]
    predictor = load_sam_predictor(weights, device)
    device_type = torch.device(device).type
    with torch.inference_mode(), torch.autocast(
        device_type,
        dtype=torch.bfloat16,
        enabled=device_type == "cuda",
    ):
        for frame in frames(cfg):
            folder = Path(options["person_mask_root"]) / frame.key
            metadata = {}
            panels = []
            if (folder / "metadata.json").exists() and all(
                (folder / (v + "_people.png")).exists() for v in CABIN
            ):
                print(frame.key, "reused", flush=True)
                continue
            for view in CABIN:
                image = read_image(
                    frame.images[view], frame.cameras[view], cfg["max_side"]
                )
                h, w = image.shape[:2]
                predictor.set_image(image[..., ::-1].copy())
                people = np.zeros((h, w), bool)
                stats = []
                selected = [
                    q
                    for q in prompts[view]
                    if q["name"].endswith("_person")
                    or q["name"]
                    in [
                        "front_left_head",
                        "front_right_head",
                        "driver",
                        "right_foreground",
                    ]
                ]
                if view == "V3":
                    selected += [
                        dict(
                            name="driver_head_arm",
                            box=[130, 40, 330, 320],
                            positive=[[205, 78], [279, 157], [284, 233]],
                            negative=[[155, 215], [263, 315]],
                        ),
                        dict(
                            name="rear_left_hand",
                            box=[110, 295, 220, 360],
                            positive=[[153, 341]],
                            negative=[[212, 306]],
                        ),
                        dict(
                            name="rear_right_hand",
                            box=[385, 290, 540, 360],
                            positive=[[447, 344]],
                            negative=[[420, 303]],
                        ),
                    ]
                if view == "V1":
                    for index, q in enumerate(selected):
                        q = dict(q)
                        if q["name"] == "front_left_person":
                            q["negative"] = [[245, 205], [190, 115], [360, 50]]
                        elif q["name"] == "rear_left_person":
                            q["negative"] = [[200, 213], [255, 260]]
                        elif q["name"] == "rear_right_person":
                            q["negative"] = [[425, 213], [383, 260]]
                        selected[index] = q
                for q in selected:
                    factor = np.array([w / 640, h / 360])
                    positive = q["positive"]
                    negative = q.get("negative", [])
                    mask, score, _ = predictor.predict(
                        point_coords=np.asarray(positive + negative) * factor,
                        point_labels=np.r_[
                            np.ones(len(positive)), np.zeros(len(negative))
                        ],
                        box=np.asarray(q["box"]) * np.tile(factor, 2),
                        multimask_output=False,
                    )
                    object_mask = mask[0].astype(bool)
                    lo = np.floor(np.array(q["box"][:2]) * factor).astype(int)
                    hi = np.ceil(np.array(q["box"][2:]) * factor).astype(int)
                    roi = np.zeros_like(object_mask)
                    roi[
                        max(0, lo[1]) : min(h, hi[1]), max(0, lo[0]) : min(w, hi[0])
                    ] = True
                    object_mask &= roi
                    if view == "V1" and q["name"] == "front_left_person":
                        silhouette = np.array(
                            [
                                [0, 360],
                                [0, 248],
                                [20, 220],
                                [20, 184],
                                [32, 165],
                                [58, 149],
                                [104, 135],
                                [154, 135],
                                [174, 145],
                                [191, 167],
                                [197, 194],
                                [189, 220],
                                [176, 238],
                                [174, 251],
                                [199, 266],
                                [232, 316],
                                [244, 360],
                            ]
                        )
                        guard = np.zeros_like(object_mask, np.uint8)
                        cv2.fillPoly(
                            guard, [np.rint(silhouette * factor).astype(np.int32)], 1
                        )
                        object_mask = guard.astype(bool)
                    elif view == "V1" and q["name"] in [
                        "rear_left_person",
                        "rear_right_person",
                    ]:
                        # Small rear occupants have weak SAM masks in this view;
                        # RGB layout envelopes conservatively cover visible bodies.
                        silhouette = (
                            [
                                [230, 98],
                                [263, 101],
                                [283, 113],
                                [287, 148],
                                [279, 163],
                                [291, 183],
                                [296, 258],
                                [280, 289],
                                [272, 236],
                                [273, 182],
                                [267, 159],
                                [244, 154],
                                [233, 129],
                            ]
                            if q["name"] == "rear_left_person"
                            else [
                                [359, 99],
                                [386, 98],
                                [409, 107],
                                [413, 136],
                                [403, 151],
                                [411, 166],
                                [406, 209],
                                [383, 237],
                                [353, 244],
                                [338, 211],
                                [340, 175],
                                [353, 157],
                                [360, 148],
                                [356, 126],
                            ]
                        )
                        guard = np.zeros_like(object_mask, np.uint8)
                        cv2.fillPoly(
                            guard,
                            [np.rint(np.asarray(silhouette) * factor).astype(np.int32)],
                            1,
                        )
                        object_mask |= guard.astype(bool)
                    people |= object_mask
                    stats.append(
                        dict(
                            name=q["name"],
                            score=float(score[0]),
                            pixels=int(object_mask.sum()),
                        )
                    )
                face = cv2.imread(
                    str(
                        Path(cfg["scene"]["window_mask_root"])
                        / frame.key
                        / (view + "_faces.png")
                    ),
                    0,
                )
                if face is not None:
                    people |= (
                        cv2.resize(face, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                    )
                people = cv2.dilate(
                    people.astype(np.uint8), np.ones((3, 3), np.uint8)
                ).astype(bool)
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(folder / (view + "_people.png")), people.astype(np.uint8) * 255
                )
                overlay = image.copy()
                overlay[people] = (
                    0.35 * overlay[people] + 0.65 * np.array([0, 0, 255])
                ).astype(np.uint8)
                panels.append(np.hstack([image, overlay]))
                metadata[view] = dict(
                    objects=stats,
                    excluded_person_pixels=int(people.sum()),
                    rgb_sha256=hashlib.sha256(
                        frame.images[view].read_bytes()
                    ).hexdigest(),
                )
            cv2.imwrite(str(folder / "people_qa.jpg"), np.vstack(panels))
            atomic_json(
                folder / "metadata.json",
                dict(
                    frame=frame.key,
                    method="RGB SAM2 person/head/hand prompts with image-layout guards; no seat prompts",
                    annotation_inputs_used=False,
                    views=metadata,
                ),
            )
            print(frame.key, flush=True)
