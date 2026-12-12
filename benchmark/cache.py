"""Match frozen RGB tracks to seats, then pack variable sets for the selector."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import GROUPS, RUNS


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area = sum(np.maximum(0, box[2:] - box[:2]).prod() for box in (a, b))
    return intersection / max(area - intersection, 1e-9)


def associate(tracks, people):
    """Use mean IoU over shared annotated views. Never use a target for matching."""
    if not tracks or not people:
        return {}
    scores = np.zeros((len(tracks), len(people)))
    for i, boxes in enumerate(tracks):
        for j, person in enumerate(people):
            overlap = [iou(box, person["boxes"][view]) for view, box in boxes.items()
                       if view in person["boxes"]]
            if overlap:
                scores[i, j] = np.mean(overlap)
    ii, jj = linear_sum_assignment(-scores)
    return {people[j]["key"]: int(i) for i, j in zip(ii, jj) if scores[i, j] >= 0.15}


def match_manifest(manifest, tasks):
    manifest = Path(manifest)
    root = manifest.parent
    records = json.loads(manifest.read_text(encoding="utf-8"))["records"]
    by_frame = defaultdict(list)
    for row in records:
        by_frame[row["frame"]].append(row)
    people = defaultdict(list)
    for t in tasks.values():
        people[t["frame"]].append(t)
    if set(by_frame) != set(people):
        raise ValueError("Prepared frames do not cover the requested capture")
    gaze_dirs = [p for p in (root / "perception").glob("*/gaze") if p.is_dir()]
    if len(gaze_dirs) != 1:
        raise ValueError(f"Expected one gaze sidecar directory under {root}/perception")
    matches = {}
    for frame, rows in by_frame.items():
        tracks = [row for row in rows if row["track"] is not None]
        if len({t["track"] for t in tracks}) != len(tracks):
            raise ValueError(f"Duplicate track in {frame}")
        boxes = []
        for row in tracks:
            with np.load(gaze_dirs[0] / frame / (row["track"] + ".npz"), allow_pickle=False) as gaze:
                boxes.append(dict(zip(gaze["views"].tolist(), gaze["boxes"])))
        for key, i in associate(boxes, people[frame]).items():
            if tracks[i]["status"] == "ok":
                matches[key] = tracks[i]
    return {key: matches[key] for key in tasks if key in matches}


def pack(manifest, tasks, output):
    """After perception, cache matched inputs without embedding ground truth."""
    matches = match_manifest(manifest, tasks)
    if not matches:
        raise ValueError("No eligible matches. Check calibration, faces and gaze inputs.")
    total = sum(r["candidates"] for r in matches.values())
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "index.json"
    if marker.exists():
        raise FileExistsError(f"Use a fresh work directory for {output}")
    points = np.lib.format.open_memmap(output / "points.npy", mode="w+", dtype="float32", shape=(total, 3))
    features = np.lib.format.open_memmap(output / "features.npy", mode="w+", dtype="float16", shape=(total, 384))
    cursor = 0
    index = []
    for key, rec in matches.items():
        n = rec["candidates"]
        with np.load(manifest.parent / rec["input"], allow_pickle=False) as arrays:
            xyz, feat = arrays["points"], arrays["features"]
            origin, rot = arrays["origin"], arrays["rotation"]
            if n <= 0 or n > 2048 or xyz.shape != (n, 3) or feat.shape != (n, 384):
                raise ValueError(f"Bad candidates for {key}")
            if origin.shape != (3,) or rot.shape != (3, 3) or not all(
                np.isfinite(a).all() for a in (origin, rot, xyz, feat)
            ):
                raise ValueError(f"Bad coordinates or features for {key}")
            points[cursor:cursor+n] = xyz
            features[cursor:cursor+n] = feat
            index.append(dict(key=key, track=rec["track"], offset=cursor, count=n,
                              origin=origin.tolist(), rotation=rot.tolist()))
        cursor += n
    points.flush()
    features.flush()
    temp = output / "index.tmp"
    temp.write_text(json.dumps(index, allow_nan=False), encoding="utf-8")
    temp.replace(marker)
    return len(index)


class Inputs:
    """Per-run memory maps keep the 384-channel descriptor store off the Python heap."""

    def __init__(self, work, tasks, runs=RUNS):
        self.tasks = tasks
        self.arrays = {}
        self.rows = []
        seen = set()
        for run in runs:
            folder = Path(work) / "packed" / run
            if not (folder / "index.json").exists():
                raise FileNotFoundError(f"Missing {folder}/index.json. Run prepare.py first.")
            index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
            points, features = (np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                for name in ("points", "features"))
            self.arrays[run] = points, features
            offset = 0
            for row in index:
                k = row["key"]
                if k not in tasks or k in seen or k.rsplit("/", 2)[0] != run:
                    raise ValueError(f"Unexpected or duplicate cached event {k}")
                if row["offset"] != offset or not 1 <= row["count"] <= 2048:
                    raise ValueError(f"Bad candidate slice for {k}")
                offset += row["count"]
                seen.add(k)
                self.rows.append(dict(row, group=tasks[k]["group"], run=run))
            if points.shape != (offset, 3) or features.shape != (offset, 384):
                raise ValueError(f"Packed input size mismatch for {run}")

    def subset(self, group, train):
        if group not in GROUPS:
            raise ValueError(group)
        rows = [r for r in self.rows if (r["group"] != group) == train]
        if not rows:
            raise ValueError(f"No usable inputs for {group}")
        return rows

    def sample(self, row):
        start = row["offset"]
        return tuple(a[start:start+row["count"]] for a in self.arrays[row["run"]])
