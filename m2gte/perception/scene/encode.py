"""Extract calibrated-view MoGe-3 depths and DINOv3 patch descriptors."""

import gc
import hashlib
import json
import os
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from m2gte.perception.backbones import DinoV3, MoGe3, read_image
from m2gte.perception.batching import bounded_map, image_batch, select_plateau
from m2gte.perception.scene.masks.policy import (
    CABIN,
    file_hash,
    masked_scene_image,
    policy_signature,
    scene_views,
)
from m2gte.perception.data import (
    atomic_json,
    atomic_npz,
    frames,
    perception_root,
    stage_path,
)


@torch.inference_mode()
def encode_views(cfg, stage):
    """Cache depth or patch descriptors on the active CUDA device."""
    if stage not in ("depth", "dino"):
        raise ValueError("Expected a depth or dino encoding stage")
    cv2.setNumThreads(1)
    runtime = cfg.get("runtime_performance", {})
    batch = None
    maximum = runtime.get(
        "max_depth_batch" if stage == "depth" else "max_dino_batch",
        64 if stage == "depth" else 256,
    )
    root = perception_root(cfg, stage)
    net = (
        MoGe3(**cfg["moge"], device="cuda")
        if stage == "depth"
        else DinoV3(**cfg["dino"], device="cuda")
    )
    pending = defaultdict(list)
    writes = []
    stats = dict(written=0, reused=0, batches=0)
    start_time = time.time()

    def descriptors():
        for frame in frames(cfg):
            for view in scene_views(frame):
                path = stage_path(root, stage, frame, view)
                if path.exists():
                    stats["reused"] += 1
                    continue
                yield frame, view, path

    def prepare(item):
        frame, view, path = item
        camera = frame.cameras[view]
        image, keep = scene_input(cfg, frame, view)
        h, w = image.shape[:2]
        x = dict(
            frame=frame.key,
            path=path,
            camera=camera.resized(w, h),
            image=image,
            keep=keep,
        )
        if stage == "dino":
            x["padded"] = cv2.copyMakeBorder(
                image, 0, (-h) % 16, 0, (-w) % 16, cv2.BORDER_REFLECT_101
            )
        return x

    def process(items, writer):
        tensor = image_batch(
            [x["image"] if stage == "depth" else x["padded"] for x in items],
            normalize=stage == "dino",
        )
        result = forward(net, tensor, items, stage)
        if stage == "depth":
            depths = result["depth"].float().cpu().numpy()
            masks = result["mask"].cpu().numpy().astype(bool)
            outputs = []
            for x, depth, mask in zip(items, depths, masks):
                if depth.shape != x["keep"].shape:
                    raise ValueError("MoGe output resolution mismatch")
                mask &= x["keep"] & np.isfinite(depth) & (depth > 0.05)
                outputs.append(
                    dict(
                        depth=np.where(mask, depth, np.nan).astype(np.float32),
                        mask=mask,
                        scene_keep_mask=x["keep"],
                        input_masked_before_moge=np.array(True),
                    )
                )
        else:
            tokens = result.float().cpu().numpy()
            outputs = []
            for x, feature in zip(items, tokens):
                h, w = x["image"].shape[:2]
                hp, wp = x["padded"].shape[:2]
                yy, xx = np.meshgrid(
                    np.arange(hp // 16) * 16 + 7.5,
                    np.arange(wp // 16) * 16 + 7.5,
                    indexing="ij",
                )
                uv = np.stack([xx.ravel(), yy.ravel()], -1)
                inside = (uv[:, 0] < w) & (uv[:, 1] < h)
                good = np.zeros(len(uv), bool)
                ij = np.rint(uv[inside]).astype(int)
                safe = (ij[:, 0] < w) & (ij[:, 1] < h)
                ids = np.flatnonzero(inside)[safe]
                good[ids] = x["keep"][ij[safe, 1], ij[safe, 0]]
                outputs.append(
                    dict(
                        features=feature[good].astype(np.float16),
                        uv=uv[good].astype(np.float32),
                    )
                )
        for x, output in zip(items, outputs):
            writes.append(writer.submit(atomic_npz, x["path"], output))
        while len(writes) > 2 * batch:
            writes.pop(0).result()
        stats["written"] += len(items)
        stats["batches"] += 1
        print(
            json.dumps(
                dict(
                    stage=stage,
                    frame=items[-1]["frame"],
                    batch_size=batch,
                    elapsed_seconds=time.time() - start_time,
                    **stats
                )
            ),
            flush=True,
        )

    with ThreadPoolExecutor(
        max_workers=runtime.get("image_workers", 6)
    ) as reader, ThreadPoolExecutor(max_workers=4) as writer:
        for x in bounded_map(
            prepare, descriptors(), reader, runtime.get("image_prefetch", 64)
        ):
            if batch is None:
                tune_path = (
                    Path(runtime["batch_tuning_root"]) / (stage + ".json")
                    if runtime.get("batch_tuning_root")
                    else root / "batch_tuning.json"
                )
                batch = autotune(
                    net,
                    x,
                    stage,
                    maximum,
                    tune_path,
                    cfg["moge" if stage == "depth" else "dino"],
                )
                if tune_path != root / "batch_tuning.json":
                    atomic_json(
                        root / "batch_tuning.json", json.loads(tune_path.read_text())
                    )
            key = x["image"].shape[:2]
            pending[key].append(x)
            if len(pending[key]) >= batch:
                process(pending.pop(key), writer)
        for items in pending.values():
            process(items, writer)
        for future in writes:
            future.result()
    atomic_json(
        root / (stage + "_last_run.json"),
        dict(batch_size=batch, elapsed_seconds=time.time() - start_time, **stats),
    )


def forward(net, tensor, items, stage):
    if stage == "depth":
        fov = torch.tensor(
            [
                np.degrees(2 * np.arctan(x["camera"].width / (2 * x["camera"].K[0, 0])))
                for x in items
            ],
            device="cuda",
            dtype=torch.float32,
        )
        return net.model.infer(
            tensor,
            fov_x=fov,
            num_tokens=net.num_tokens,
            refine_steps=net.refine_steps,
            use_fp16=True,
        )
    with torch.autocast("cuda", dtype=torch.float16):
        result = net.model.forward_features(tensor)
    return result[:, net.model.num_prefix_tokens :]


def autotune(net, sample, stage, maximum, path, model_config=None):
    identity = dict(
        gpu=torch.cuda.get_device_name(),
        maximum=maximum,
        stage=stage,
        image_shape=list(sample["image"].shape),
        model_config=model_config,
    )
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("identity") == identity:
            return saved["batch_size"]
    trials = []
    capacity = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).total_memory
    reference = None
    for size in [b for b in [1, 2, 4, 8, 16, 32, 64, 128, 256] if b <= maximum]:
        tensor = result = None
        try:
            items = [sample] * size
            tensor = image_batch(
                [x["image"] if stage == "depth" else x["padded"] for x in items],
                normalize=stage == "dino",
            )
            torch.cuda.reset_peak_memory_stats()
            result = forward(net, tensor, items, stage)
            torch.cuda.synchronize()
            del result
            result = None
            start = time.perf_counter()
            for _ in range(2):
                result = forward(net, tensor, items, stage)
                torch.cuda.synchronize()
                del result
                result = None
            seconds = (time.perf_counter() - start) / 2
            memory = torch.cuda.max_memory_allocated()
            result = forward(net, tensor, items, stage)
            if stage == "depth":
                probe = result["depth"][0].float().cpu().numpy()
                valid = result["mask"][0].cpu().numpy().astype(bool)
            else:
                probe = result[0].float().cpu().numpy()
                valid = np.isfinite(probe)
            if not np.isfinite(probe[valid]).all():
                raise ValueError("Nonfinite perception probe")
            if reference is None:
                reference = (probe.copy(), valid.copy())
            common = valid & reference[1]
            diagnostic = dict(
                valid_agreement=float(np.mean(valid == reference[1])),
                max_abs_difference=(
                    float(np.max(np.abs(probe[common] - reference[0][common])))
                    if common.any()
                    else None
                ),
            )
            if stage == "depth" and common.any():
                diagnostic["mean_relative_depth_difference"] = float(
                    np.mean(
                        np.abs(probe[common] - reference[0][common])
                        / np.maximum(np.abs(reference[0][common]), 1e-6)
                    )
                )
            if stage == "dino":
                diagnostic["relative_feature_l2"] = float(
                    np.linalg.norm(probe - reference[0])
                    / max(np.linalg.norm(reference[0]), 1e-12)
                )
            trials.append(
                dict(
                    batch=size,
                    seconds=seconds,
                    images_per_second=size / seconds,
                    peak_bytes=memory,
                    numerical_diagnostic=diagnostic,
                )
            )
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(batch=size, status="out_of_memory"))
            break
        finally:
            del tensor, result
            gc.collect()
            torch.cuda.empty_cache()
    safe = [
        t
        for t in trials
        if "images_per_second" in t and t["peak_bytes"] < 0.85 * capacity
    ]
    if not safe:
        raise RuntimeError("No inference batch fits reserved 15% GPU headroom")
    best = select_plateau(safe, "images_per_second")
    report = dict(
        stage=stage,
        batch_size=best["batch"],
        trials=trials,
        gpu=torch.cuda.get_device_name(),
        headroom_fraction=0.15,
        selection_uses_GT=False,
        identity=identity,
    )
    atomic_json(path, report)
    print(json.dumps(report), flush=True)
    return best["batch"]


@lru_cache(maxsize=16)
def _setup(base, data_root, max_side, scene, reference):
    cfg = dict(scene=json.loads(scene), frozen_scene_policy=json.loads(reference))
    policy = policy_signature(cfg)
    identity = dict(
        source_sha256=file_hash(__file__),
        max_side=max_side,
        data_root=data_root,
        policy=policy,
    )
    root = (
        Path(base)
        / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    )
    masks = {
        name: {
            str(relative).replace("\\", "/"): digest
            for relative, digest in policy.get(name + "_content", [])
        }
        for name in ("window_mask_root", "foreground_keep_root")
    }
    return root, masks


def _configuration(cfg):
    runtime = cfg["runtime_performance"]
    return _setup(
        runtime["prepared_scene_root"],
        cfg["data_root"],
        cfg.get("max_side", 640),
        json.dumps(cfg["scene"], sort_keys=True),
        json.dumps(cfg.get("frozen_scene_policy"), sort_keys=True),
    )


def cache_root(cfg):
    runtime = cfg.get("runtime_performance", {})
    if not runtime.get("prepared_scene_cache"):
        return None
    return _configuration(cfg)[0]


def _identity(cfg, frame, view):
    rgb = Path(frame.images[view])
    stat = rgb.stat()
    c = frame.cameras[view]
    masks = {}
    if view in CABIN:
        expected_masks = _configuration(cfg)[1]
        for name in ("window_mask_root", "foreground_keep_root"):
            if not cfg["scene"].get(name):
                continue
            base = Path(cfg["scene"][name])
            paths = [base / frame.key / (view + ".png"), base / (view + ".png")]
            path = next((p for p in paths if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(paths[0])
            digest = file_hash(path)
            relative = path.relative_to(base).as_posix()
            expected = expected_masks[name].get(relative)
            if expected != digest:
                raise ValueError(
                    "Frozen scene mask changed during prepared-image reuse"
                )
            masks[str(path.resolve())] = digest
    return dict(
        rgb=str(rgb.resolve()),
        rgb_stamp=[stat.st_size, stat.st_mtime_ns],
        masks=masks,
        camera=dict(
            K=c.K.tolist(),
            T=c.T.tolist(),
            dist=c.dist.tolist(),
            width=c.width,
            height=c.height,
        ),
    )


def _write_array(path, array):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
    os.replace(temp, path)


def _array_hash(path):
    # Persistent/overlay filesystems may keep the same size and timestamp after
    # a rapid overwrite. Never reuse a stamped digest for these fixed-size arrays.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_input(cfg, frame, view):
    root = cache_root(cfg)
    if root is None:
        raw = read_image(
            frame.images[view], frame.cameras[view], cfg.get("max_side", 640)
        )
        return masked_scene_image(cfg, frame, view, raw)
    identity = _identity(cfg, frame, view)
    folder = root / frame.key
    meta = folder / (view + ".json")
    image_path = folder / (view + ".rgb.npy")
    keep_path = folder / (view + ".keep.npy")
    if meta.exists():
        saved = json.loads(meta.read_text())
        if saved["identity"] == identity:
            for p in (image_path, keep_path):
                if not p.is_file() or _array_hash(p) != saved["files"][p.name]:
                    raise ValueError("Prepared scene cache content changed: " + str(p))
            image = np.load(image_path, allow_pickle=False)
            keep = np.load(keep_path, allow_pickle=False)
            if (
                image.dtype != np.uint8
                or keep.dtype != np.bool_
                or image.shape != (*keep.shape, 3)
            ):
                raise ValueError("Prepared scene cache dtype/shape changed")
            return image, keep
    raw = read_image(frame.images[view], frame.cameras[view], cfg.get("max_side", 640))
    image, keep = masked_scene_image(cfg, frame, view, raw)
    folder.mkdir(parents=True, exist_ok=True)
    _write_array(image_path, image)
    _write_array(keep_path, keep)
    saved = dict(
        identity=identity,
        rgb_sha256=file_hash(frame.images[view]),
        files={p.name: _array_hash(p) for p in (image_path, keep_path)},
    )
    temp = meta.with_name(meta.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(saved, sort_keys=True))
    os.replace(temp, meta)
    return image, keep
