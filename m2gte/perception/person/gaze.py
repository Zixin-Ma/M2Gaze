"""Estimate gaze from normalized RGB face crops and form per-frame occupant tracks."""

import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from m2gte.perception.backbones import UniGaze, read_image
from m2gte.perception.batching import bounded_map, select_plateau
from m2gte.perception.person.faces import (
    FacePreprocessingError,
    OfficialNormalizer,
    SFDDetector,
    associate_faces,
)
from m2gte.perception.camera import unigaze_direction
from m2gte.perception.data import (
    atomic_json,
    atomic_npz,
    frames,
    load_npz,
    perception_root,
    stage_path,
)


def extract_landmarks(config, device):
    """Detect faces and prepare normalized crops for gaze inference."""
    root = perception_root(config, "faces")
    options = config["gaze_preprocessing"]
    detector = SFDDetector(device, options["detector_scale"])
    normalizer = OfficialNormalizer(
        config["unigaze"]["repo"],
        max_head_angle_deg=options["max_head_angle_deg"],
    )
    stats = dict(frames=0, detected_faces=0, accepted_faces=0, reused=0)
    rejections = []
    for frame in frames(config):
        for view, camera in frame.cameras.items():
            path = stage_path(root, "faces", frame, view)
            if path.exists():
                stats["reused"] += 1
                continue
            image = read_image(frame.images[view], camera)
            detected = detector.detect(image)
            prepared = []
            stats["detected_faces"] += len(detected)
            for i, lm in enumerate(detected):
                try:
                    prepared.append(normalizer.prepare(image, camera, lm))
                except FacePreprocessingError as e:
                    rejections.append(
                        dict(frame=frame.key, view=view, index=i, reason=str(e))
                    )
            fields = {
                "crop": (224, 224, 3),
                "R": (3, 3),
                "origin": (3,),
                "eye_mid_uv": (2,),
                "box": (4,),
                "landmarks": (68, 2),
                "quality": (3,),
            }
            data = {
                k: (
                    np.stack([p[k] for p in prepared])
                    if prepared
                    else np.empty((0, *shape), np.uint8 if k == "crop" else float)
                )
                for k, shape in fields.items()
            }
            data["reprojection_error_px"] = np.array(
                [p["reprojection_error_px"] for p in prepared]
            )
            atomic_npz(path, data)
            stats["accepted_faces"] += len(prepared)
        stats["frames"] += 1
    atomic_json(root / "landmark_summary.json", stats)
    atomic_json(root / "landmark_rejections.json", rejections)
    return stats


def tune(network, crop, maximum, path, model_config=None):
    identity = dict(
        gpu=torch.cuda.get_device_name(),
        maximum=maximum,
        image_shape=list(crop.shape),
        model_config=model_config,
    )
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("identity") == identity:
            network.batch_size = saved["batch_size"]
            return saved["batch_size"]
    trials = []
    reference = None
    capacity = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).total_memory
    for batch in [b for b in [1, 2, 4, 8, 16, 32, 64, 128] if b <= maximum]:
        try:
            network.batch_size = batch
            images = np.repeat(crop[None], batch, axis=0)
            torch.cuda.reset_peak_memory_stats()
            network.predict_normalized(images)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(2):
                probe = network.predict_normalized(images)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) / 2
            if not np.isfinite(probe).all():
                raise ValueError("Nonfinite gaze probe")
            if reference is None:
                reference = probe[0].copy()
            trials.append(
                dict(
                    batch=batch,
                    seconds=elapsed,
                    crops_per_second=batch / elapsed,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    max_angle_component_difference_rad=float(
                        np.max(np.abs(probe[0] - reference))
                    ),
                )
            )
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(batch=batch, status="out_of_memory"))
            break
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    safe = [
        t
        for t in trials
        if "crops_per_second" in t and t["peak_bytes"] < 0.85 * capacity
    ]
    if not safe:
        raise RuntimeError("No safe UniGaze batch")
    best = select_plateau(safe, "crops_per_second")
    network.batch_size = best["batch"]
    report = dict(
        batch_size=best["batch"],
        trials=trials,
        selection_uses_GT=False,
        headroom_fraction=0.15,
        identity=identity,
    )
    atomic_json(path, report)
    print(json.dumps(report), flush=True)
    return best["batch"]


def build_nodes(prepared, predictions):
    """Map each gaze prediction to its camera and face crop."""
    nodes = []
    offset = 0
    for view, camera, data in prepared:
        for i, angles in enumerate(predictions[offset : offset + len(data["crop"])]):
            nodes.append(
                dict(
                    view=view,
                    index=i,
                    origin=data["origin"][i],
                    eye_mid_uv=data["eye_mid_uv"][i],
                    box=data["box"][i],
                    quality=data["quality"][i],
                    direction=camera.T[:3, :3].T
                    @ unigaze_direction(angles, data["R"][i]),
                )
            )
        offset += len(data["crop"])
    if offset != len(predictions):
        raise ValueError("Gaze crop/prediction count mismatch")
    return nodes


def extract_gaze(config, network):
    """Batch the crops, then associate calibrated gaze estimates within each frame."""
    root = perception_root(config, "gaze")
    faces_root = perception_root(config, "faces")
    opts = config["runtime_performance"]
    stats = dict(
        stage="gaze",
        frames=0,
        detected_faces=0,
        accepted_faces=0,
        tracks=0,
        reused=0,
        dataset_keypoints_used=False,
        dataset_boxes_used_for_inference=False,
    )
    buffer = []
    count = 0
    batch = None
    start_time = time.time()

    def prepare(frame):
        marker = root / "tracks" / (frame.key + ".json")
        if marker.exists():
            return frame, None
        return frame, [
            (v, c, load_npz(stage_path(faces_root, "faces", frame, v)))
            for v, c in frame.cameras.items()
        ]

    def flush():
        all_crops = [
            data["crop"] for f, p in buffer for v, c, data in p if len(data["crop"])
        ]
        predictions = (
            network.predict_normalized(np.concatenate(all_crops))
            if all_crops
            else np.empty((0, 2), np.float32)
        )
        offset = 0
        for frame, prepared in buffer:
            n = sum(len(d["crop"]) for v, c, d in prepared)
            nodes = build_nodes(prepared, predictions[offset : offset + n])
            offset += n
            tracks = []
            for i, cluster in enumerate(associate_faces(nodes, frame.cameras)):
                name = f"track_{i:03d}"
                ns = [nodes[j] for j in cluster["indices"]]
                atomic_npz(
                    stage_path(root, "gaze", frame, name),
                    dict(
                        origin=cluster["origin"],
                        directions=np.stack([n["direction"] for n in ns]),
                        quality=np.stack([n["quality"] for n in ns]),
                        views=np.array([n["view"] for n in ns]),
                        boxes=np.stack([n["box"] for n in ns]),
                        geometry_source=np.array("SFD_FAN_official_six_point_PnP"),
                        input_source=np.array("RGB_only"),
                    ),
                )
                tracks.append(name)
            atomic_json(
                root / "tracks" / (frame.key + ".json"),
                dict(tracks=tracks, annotation_inputs_used=False),
            )
            stats["frames"] += 1
            stats["tracks"] += len(tracks)
            print(
                json.dumps(
                    dict(
                        frame=frame.key,
                        batch_size=batch,
                        elapsed_seconds=time.time() - start_time,
                        **stats,
                    )
                ),
                flush=True,
            )
        if offset != len(predictions):
            raise ValueError("Cross-frame prediction mapping changed")

    with ThreadPoolExecutor(max_workers=opts.get("image_workers", 6)) as reader:
        for frame, prepared in bounded_map(
            prepare,
            frames(config),
            reader,
            16,
        ):
            if prepared is None:
                stats["frames"] += 1
                stats["reused"] += 1
                continue
            crops = [d["crop"] for v, c, d in prepared if len(d["crop"])]
            if batch is None and crops:
                batch = tune(
                    network,
                    crops[0][0],
                    opts.get("max_gaze_batch", 128),
                    root / "batch_tuning.json",
                    config["unigaze"],
                )
            buffer.append((frame, prepared))
            count += sum(len(x) for x in crops)
            if count >= (batch or 128) or len(buffer) >= 16:
                flush()
                buffer = []
                count = 0
        if buffer:
            flush()
    stats.update(batch_size=batch, elapsed_seconds=time.time() - start_time)
    atomic_json(root / "gaze_last_run.json", stats)
    atomic_json(root / "gaze_rejections.json", [])
    return stats


def _main():
    """Run the gaze backbone with its own Python dependencies."""
    from argparse import ArgumentParser
    from pathlib import Path

    import yaml

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("device")
    parser.add_argument("threads", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    torch.set_num_threads(args.threads)
    with torch.cuda.device(args.device):
        network = UniGaze(**config["unigaze"], device=args.device)
        extract_gaze(config, network)


if __name__ == "__main__":
    _main()
