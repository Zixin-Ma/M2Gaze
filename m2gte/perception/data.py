"""Read synchronized captures and store perception arrays."""

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from m2gte.perception.camera import Camera, UE_TO_RIG
from m2gte.perception.scene.masks.policy import policy_signature


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Frame:
    key: str
    cameras: dict[str, Camera]
    images: dict[str, Path]


def capture_frames(root, run_keys=None):
    """Read the synchronized image paths and camera calibration for each frame."""
    for path in sorted(Path(root).glob("group_*/run_*/manifest.json")):
        run = path.parent
        group = run.parent.name
        if run_keys is not None and group + "/" + run.name not in run_keys:
            continue
        m = read_json(path)
        B = np.eye(4)
        B[:3, :3] = UE_TO_RIG
        cameras = {
            v: Camera(
                v,
                c["K"],
                np.asarray(c["T_camera_cv_from_vehicle_ue"]) @ B,
                c["width"],
                c["height"],
            )
            for v, c in m["cameras"].items()
        }
        for row in read_jsonl(run / "frames.jsonl"):
            fid = int(row["frame_id"])
            yield Frame(
                f"{group}/{run.name}/{fid:06d}",
                cameras,
                {v: run / "images" / v / f"{fid:06d}.png" for v in cameras},
            )


def frames(config, max_frames=None):
    """Yield the selected synchronized frames."""
    subset = set(config.get("frame_keys") or [])
    runs = {key.rsplit("/", 1)[0] for key in subset} or None
    count = 0
    for frame in capture_frames(config["data_root"], run_keys=runs):
        if subset and frame.key not in subset:
            continue
        yield frame
        count += 1
        if max_frames is not None and count >= max_frames:
            return


BUFFER_LIMIT = 32 * 1024 * 1024


def read_archive(path, copy=False):
    path = Path(path)
    source = (
        io.BytesIO(path.read_bytes()) if path.stat().st_size <= BUFFER_LIMIT else path
    )
    with np.load(source, allow_pickle=False) as archive:
        return {
            key: archive[key].copy() if copy else archive[key] for key in archive.files
        }


def save_archive(path, arrays):
    # Stream large arrays to disk to bound the writer's memory usage.
    if sum(np.asarray(value).nbytes for value in arrays.values()) > BUFFER_LIMIT:
        np.savez_compressed(path, **arrays)
        return
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    with Path(path).open("wb") as output:
        output.write(buffer.getbuffer())


def perception_root(config, stage):
    """Key intermediate arrays by the inputs used by that stage."""
    relevant = {
        "data_root": config["data_root"],
        "max_side": config.get("max_side", 640),
        "stage": stage,
    }
    model_key = {"depth": "moge", "dino": "dino", "gaze": "unigaze"}.get(stage)
    if stage in ("depth", "dino"):
        relevant["scene"] = policy_signature(config)
    if model_key:
        relevant["model"] = config[model_key]
        weights = Path(config[model_key]["weights"])
        stat = weights.stat()
        relevant["weights_stamp"] = [stat.st_size, stat.st_mtime_ns]
    if stage in ("faces", "gaze"):
        from m2gte.perception.person.faces import source_hash

        relevant["face_geometry"] = source_hash(config["unigaze"]["repo"])
        relevant["preprocessing"] = config["gaze_preprocessing"]
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    return Path(config["cache_root"]) / "perception" / digest


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def atomic_npz(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    save_archive(tmp, data)
    os.replace(tmp, path)


def load_npz(path):
    return read_archive(path)


def stage_path(root, stage, frame, name):
    return root / stage / frame.key / (name + ".npz")
