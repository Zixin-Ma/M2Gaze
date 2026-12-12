"""Prepare M2GTE candidate inputs and score them with the selector."""

import hashlib
import json
import subprocess
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
import yaml

from m2gte import CandidateTransformer, to_vehicle
from m2gte.perception.data import (
    atomic_json,
    atomic_npz,
    frames,
    load_npz,
    perception_root,
    read_jsonl,
    stage_path,
)

ASSETS = Path(__file__).with_name("assets")
WEIGHTS = {
    "unigaze": "unigaze_h14_joint.safetensors",
    "moge": "moge_model.pt",
    "dino": "dino_model.safetensors",
    "sam2": "sam2.1_hiera_tiny.pt",
    "loftr": "loftr_indoor_ds_new.ckpt",
}


def parameters():
    """Read the M2GTE parameters used by the capture pipeline."""
    return yaml.safe_load((ASSETS / "parameters.yaml").read_text(encoding="utf-8"))


def prepare(
    data_root,
    work_dir,
    weights,
    unigaze_repo,
    moge_repo,
    *,
    gaze_python,
    device="cuda",
    runs=None,
    threads=4,
):
    """Run frozen RGB perception and write a manifest of selector-ready inputs."""
    device = torch.device(device)
    if threads < 1:
        raise ValueError("threads must be positive")
    paths = [
        Path(path).expanduser().resolve()
        for path in (
            data_root,
            work_dir,
            weights,
            unigaze_repo,
            moge_repo,
        )
    ]
    config, selection, sam_weights, work = _configure(*paths, device, runs)
    gaze_python = Path(gaze_python).expanduser()
    if not gaze_python.is_file():
        raise FileNotFoundError(
            f"Gaze environment Python executable missing: {gaze_python}"
        )
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Full RGB preparation requires CUDA for MoGe-3 sparse refinement"
        )

    from m2gte.perception.person.gaze import extract_landmarks
    from m2gte.perception.scene.cabin import prepare_static_cabin
    from m2gte.perception.scene.encode import encode_views
    from m2gte.perception.scene.masks.people import write_person_masks
    from m2gte.perception.scene.masks.windows import write_window_masks

    work.mkdir(parents=True, exist_ok=True)
    settings_file = work / "perception.yaml"
    with FileLock(str(work / ".prepare.lock"), timeout=0), torch.cuda.device(device):
        torch.set_num_threads(threads)
        write_window_masks(config, sam_weights, str(device), threads=threads)
        write_person_masks(config, sam_weights, str(device))
        _freeze_masks(config, work)
        _write_settings(settings_file, config)

        extract_landmarks(config, str(device))
        # UniGaze runs in its own Python environment.
        subprocess.run(
            [
                str(gaze_python.absolute()),
                "-m",
                "m2gte.perception.person.gaze",
                str(settings_file),
                str(device),
                str(threads),
            ],
            check=True,
        )
        for stage in ("depth", "dino"):
            encode_views(config, stage)

        static = prepare_static_cabin(config)
        return _build_selector_inputs(config, selection, static, work)


@torch.inference_mode()
def select_target(model, inputs):
    """Select a candidate and restore its 3D target to the vehicle frame."""
    parameter = next(model.parameters())
    options = dict(device=parameter.device, dtype=parameter.dtype)
    points = torch.as_tensor(inputs["points"], **options).unsqueeze(0)
    features = torch.as_tensor(inputs["features"], **options).unsqueeze(0)
    mask = torch.ones(points.shape[:2], dtype=torch.bool, device=parameter.device)
    chosen = model(points, features, mask)
    origin = torch.as_tensor(inputs["origin"], device=parameter.device)
    rotation = torch.as_tensor(inputs["rotation"], device=parameter.device)
    point = to_vehicle(chosen["point"][0], origin, rotation)
    return int(chosen["index"].item()), point.cpu().numpy()


def predict(manifest, checkpoint, output, *, device="cpu"):
    """Apply an M2GTE checkpoint and project each predicted point into calibrated views."""
    from m2gte.perception.camera import Camera

    manifest = Path(manifest)
    index = json.loads(manifest.read_text(encoding="utf-8"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options = dict(payload["model_options"])
    encoding = options.pop("position_encoding", "direction_log_balanced")
    if encoding.split("_", 3)[:3] != ["direction", "log", "balanced"]:
        raise ValueError("Expected a direction and log-range selector checkpoint")
    model = CandidateTransformer(**options)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    cameras = {
        session: {view: Camera(view, **camera) for view, camera in views.items()}
        for session, views in index["cameras"].items()
    }
    rows = []
    for row in index["records"]:
        result = {key: row[key] for key in ("frame", "track", "status")}
        if row["status"] == "ok":
            inputs = load_npz(manifest.parent / row["input"])
            selected, point = select_target(model, inputs)
            projected = {}
            session = row["frame"].rsplit("/", 1)[0]
            for name, camera in cameras[session].items():
                uv, z = camera.project(point[None])
                if z[0] > 0 and np.isfinite(uv[0]).all():
                    projected[name] = uv[0].tolist()
            result.update(
                candidate_index=selected,
                target_vehicle_m=point.tolist(),
                projections_px=projected,
            )
        rows.append(result)
    atomic_json(Path(output), rows)
    return Path(output)


def _capture_frames(root, runs):
    manifests = {
        path.parent.relative_to(root).as_posix(): path
        for path in root.glob("group_*/run_*/manifest.json")
    }
    selected = sorted(set(runs) if runs else manifests)
    if not selected:
        raise FileNotFoundError(f"No group_*/run_*/manifest.json captures in {root}")
    missing = set(selected) - manifests.keys()
    if missing:
        raise FileNotFoundError(f"Capture runs missing from {root}: {sorted(missing)}")
    first, all_frames = [], []
    provenance = hashlib.sha256()
    for run in selected:
        manifest = manifests[run]
        committed = manifest.with_name("frames.jsonl")
        keys = [f"{run}/{int(row['frame_id']):06d}" for row in read_jsonl(committed)]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(
                f"Expected nonempty, unique committed frames in {committed}"
            )
        first.append(keys[0])
        all_frames.extend(keys)
        provenance.update(manifest.read_bytes())
        provenance.update(committed.read_bytes())
    return first, all_frames, provenance.hexdigest()


def _configure(data_root, work_dir, weights, unigaze_repo, moge_repo, device, runs):
    first, committed, capture_hash = _capture_frames(data_root, runs)
    checkpoints = {name: weights / file for name, file in WEIGHTS.items()}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen checkpoint {path}")
    for path in (
        unigaze_repo / "unigaze/gazelib/gaze/normalize.py",
        unigaze_repo / "unigaze_easy/src/unigaze",
        unigaze_repo / "unigaze/data/face_model.txt",
        moge_repo / "moge/model/v3.py",
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Upstream repository file or directory missing: {path}"
            )

    settings = parameters()
    config, selection = settings["perception"], settings["candidates"]
    config.update(data_root=str(data_root), frame_keys=committed)
    config["unigaze"].update(
        repo=str(unigaze_repo), weights=str(checkpoints["unigaze"])
    )
    config["moge"].update(repo=str(moge_repo), weights=str(checkpoints["moge"]))
    config["dino"]["weights"] = str(checkpoints["dino"])
    config["scene"]["window_polygons"] = str(ASSETS / "window_apertures.json")
    config["cabin_warmup"]["frame_keys"] = first
    config["cabin_warmup"]["static_rgb_constraints"].update(
        weights=str(checkpoints["loftr"]), device=str(device)
    )

    # Capture metadata, masks and checkpoint stamps identify each cache.
    identity = dict(
        settings=settings,
        captures=capture_hash,
        device=str(device),
        aperture_sha256=hashlib.sha256(
            (ASSETS / "window_apertures.json").read_bytes()
        ).hexdigest(),
        weights={
            name: [str(path), path.stat().st_size, path.stat().st_mtime_ns]
            for name, path in checkpoints.items()
        },
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    work = work_dir / key
    config["cache_root"] = str(work)
    config["scene"]["window_mask_root"] = str(work / "masks/windows")
    config["cabin_warmup"].update(
        person_mask_root=str(work / "masks/people"),
        static_geometry_cache=str(work / "static"),
    )
    config["runtime_performance"].update(
        batch_tuning_root=str(work / "batch_tuning"),
        prepared_scene_root=str(work / "prepared_rgb"),
    )
    return config, selection, checkpoints["sam2"], work


def _write_settings(path, config):
    temporary = path.with_suffix(".tmp.yaml")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def _freeze_masks(config, work):
    from m2gte.perception.scene.masks.policy import file_hash, policy_signature

    index = work / "masks/scene_policy.json"
    atomic_json(
        index, dict(scene_definition=config["scene"], policy=policy_signature(config))
    )
    config["frozen_scene_policy"] = dict(file=str(index), sha256=file_hash(index))


def _build_selector_inputs(config, selection, static, work):
    from m2gte.perception.scene.frame import build_frame_scene
    from m2gte.perception.candidates.coordinates import pack_candidates
    from m2gte.perception.candidates.first_hit import build_index, candidates

    rows = []
    cameras = {}
    gaze_root = perception_root(config, "gaze")
    preprocessing = selection["preprocessing"]
    options = selection["first_hit"]
    for frame in frames(config):
        session = frame.key.rsplit("/", 1)[0]
        if session not in cameras:
            cameras[session] = {
                view: dict(
                    K=c.K.tolist(),
                    T=c.T.tolist(),
                    dist=c.dist.tolist(),
                    width=c.width,
                    height=c.height,
                )
                for view, c in frame.cameras.items()
            }
        tracks = json.loads(
            (gaze_root / "tracks" / (frame.key + ".json")).read_text(encoding="utf-8")
        )["tracks"]
        if not tracks:
            rows.append(dict(frame=frame.key, track=None, status="no_person"))
            continue

        scene = build_frame_scene(config, frame, static[session], options)
        index = build_index(scene)
        for name in tracks:
            gaze = load_npz(stage_path(gaze_root, "gaze", frame, name))
            source, _, _ = candidates(
                scene, gaze, options, index=index, **preprocessing
            )
            row = dict(frame=frame.key, track=name, status="no_candidates")
            if source is not None and len(source["points"]):
                arrays = pack_candidates(source, gaze)
                relative_path = Path("selector_inputs") / frame.key / (name + ".npz")
                atomic_npz(work / relative_path, arrays)
                row.update(
                    status="ok",
                    input=relative_path.as_posix(),
                    candidates=len(arrays["points"]),
                )
            rows.append(row)
        print(f"{frame.key}: prepared {len(tracks)} gaze tracks", flush=True)

    output = work / "inputs.json"
    atomic_json(
        output,
        dict(
            coordinate_frame="gaze_X_right_Y_down_Z_forward",
            unit="metre",
            cameras=cameras,
            records=rows,
        ),
    )
    return output
