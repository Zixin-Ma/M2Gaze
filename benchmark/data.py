"""Build the fixed M2Gaze evaluation population from the released annotations."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
GROUPS = ("group_01", "group_02", "group_03")
RUNS = tuple(f"{g}/run_{i:02d}" for g in GROUPS for i in range(1, 21))
DATA = Path("../M2Gaze_data")
WORK = Path("runs/m2gte")
UE_TO_RIG = np.diag([1., -1., 1.])
BASIS = np.diag([1., -1., 1., 1.])


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_tables(open_file):
    def table(name):
        with open_file(name + ".jsonl") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    with open_file("manifest.json") as stream:
        cameras = json.load(stream)["cameras"]
    frames = {row["frame_id"]: row["vehicle_pose_world"] for row in table("frames")}
    targets = {(t["frame_id"], t["target_id"]): t for t in table("targets")}
    projections = defaultdict(dict)
    for p in table("projections"):
        projections[p["frame_id"], p["seat_id"]][p["camera_id"]] = p
    return cameras, frames, targets, projections, list(table("gaze_samples"))


def tables(root, run):
    # Scoring archived predictions needs only the five metadata files in each run.
    folder = root / run
    if (folder / "manifest.json").is_file():
        return read_tables(lambda name: (folder / name).open("rb"))
    archive = root / ("M2Gaze_" + run.split("/")[0] + ".zip")
    if not archive.is_file():
        raise FileNotFoundError(f"Expected {folder}/manifest.json or {archive}")
    with ZipFile(archive) as z:
        return read_tables(lambda name: z.open(f"{run}/{name}"))


def fixed_views(choice, cameras, projections, target):
    if not choice:
        return []
    view, source = choice
    c = cameras[view]
    k = np.asarray(c["K"], dtype=float)
    transform = np.asarray(c["T_camera_cv_from_vehicle_ue"]) @ BASIS
    if source == "g":
        xyz = transform[:3] @ np.r_[target, 1.]
        uvw = k @ xyz
        uv = uvw[:2] / uvw[2]
    else:
        field = {"s": "target_supervision_uv_px", "p": "target_projected_uv_px"}[source]
        uv = projections[view][field]
    return [dict(view=view, K=k, T=transform, size=[c["width"], c["height"]], gt_uv=uv)]


def read_run(root, run, choices):
    cameras, frames, targets, projections, samples = tables(root, run)
    rows = []
    for g in samples:
        fid, seat = g["frame_id"], g["seat_id"]
        frame = f"{run}/{fid:06d}"
        key = f"{frame}/{seat}"
        pose = frames[fid]
        target = targets[fid, g["target_id"]]
        rotation = Rotation.from_quat(pose["rotation_world_xyzw"]).as_matrix()
        xyz = np.asarray(target["position_world_m"]) - pose["position_world_m"]
        y = UE_TO_RIG @ (rotation.T @ xyz)
        eye = UE_TO_RIG @ ((np.asarray(g["left_eye_origin_vehicle_m"])
                            + g["right_eye_origin_vehicle_m"]) / 2)
        viewing = projections[fid, seat]
        boxes = {cam: p["face_bbox_px"] for cam, p in viewing.items() if p["face_bbox_valid"]}
        rows.append(dict(
            key=key, pair_id=key, frame=frame, seat=seat, group=run.split("/")[0],
            subject=g["subject_id"], category=target["type"], target_vehicle=y,
            gt_range_m=float(np.linalg.norm(y - eye)),
            gt_direction=UE_TO_RIG @ np.asarray(g["face_to_target_direction_vehicle"]),
            views=fixed_views(choices[key], cameras, viewing, y), boxes=boxes,
        ))
    return rows


def load_tasks(root, runs=RUNS):
    choices = read_gzip(HERE / "cameras.json.gz")
    requested = set(runs)
    if not requested or requested - set(RUNS):
        raise ValueError("Expected M2Gaze runs such as group_01/run_01")
    tasks = {}
    identities = {}
    for run in sorted(requested):
        for t in read_run(Path(root), run, choices):
            if t["key"] in tasks:
                raise ValueError(f"Duplicate event {t['key']}")
            if identities.setdefault(t["subject"], t["group"]) != t["group"]:
                raise ValueError("Subject present in multiple folds")
            tasks[t["key"]] = t
    expected = {k for k in choices if k.rsplit("/", 2)[0] in requested}
    if set(tasks) != expected:
        raise ValueError(f"Annotation coverage differs from the protocol ({len(tasks)}/{len(expected)})")
    if requested == set(RUNS):
        if len(tasks) != 19800 or sum(len(t["views"]) for t in tasks.values()) != 19797:
            raise ValueError("Unexpected M2Gaze evaluation population")
        if any(sum(g == group for g in identities.values()) != 8 for group in GROUPS):
            raise ValueError("Expected eight identities per held-out group")
    return tasks
