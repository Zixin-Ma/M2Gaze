"""Check the annotation join, training split, saved weights and fixed denominators."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmark.cache import Inputs, associate, pack
from benchmark.data import GROUPS, HERE, read_gzip
from benchmark.selector import predict_group
from evaluate import score
from train import train_fold


class TestBenchmark(unittest.TestCase):
    def test_archive(self):
        cameras = read_gzip(HERE / "cameras.json.gz")
        saved = read_gzip(HERE / "predictions.json.gz")
        self.assertEqual(len(cameras), 19800)
        self.assertEqual(sum(bool(v) for v in cameras.values()), 19797)
        self.assertEqual(len(saved), 19785)
        self.assertTrue(set(saved) <= set(cameras))
        for group, expected in zip(GROUPS, (6595, 6596, 6594)):
            self.assertEqual(sum(k.startswith(group + "/") for k in cameras), 6600)
            self.assertEqual(sum(k.startswith(group + "/") for k in saved), expected)

    def test_iou_matching(self):
        left = {"V1": [0, 0, 10, 10]}
        right = {"V1": [20, 0, 30, 10]}
        people = [dict(key="driver", boxes=left), dict(key="passenger", boxes=right)]
        self.assertEqual(associate([right, left], people), {"driver": 1, "passenger": 0})
        self.assertEqual(associate([{"V1": [9, 0, 18, 10]}], people), {})

    def test_fold_round_trip(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = {}
            runs = []
            for i, group in enumerate(GROUPS):
                run = group + "/run_01"
                runs.append(run)
                frame = run + "/000001"
                key = frame + "/Driver"
                cameras = [dict(view="V1", K=np.eye(3), T=np.eye(4),
                                gt_uv=[0, 0], size=[640, 480])]
                tasks[key] = dict(
                    key=key, frame=frame, pair_id=key, group=group, subject=str(i),
                    target_vehicle=np.array([0., 0., 2.]), gt_range_m=2.,
                    gt_direction=np.array([0., 0., 1.]), views=cameras,
                    boxes={"V1": [0, 0, 10, 10]},
                )
                sidecar = root / "perception" / "sample" / "gaze" / frame
                sidecar.mkdir(parents=True)
                np.savez(sidecar / "track.npz", views=["V1"], boxes=[[0, 0, 10, 10]])
                n = i + 2
                np.savez(root / "x.npz", origin=np.zeros(3), rotation=np.eye(3),
                         points=np.column_stack((np.arange(n), np.zeros(n), np.ones(n)*2)),
                         features=np.zeros((n, 384), np.float16))
                row = dict(frame=frame, track="track", candidates=n, input="x.npz", status="ok")
                path = root / "inputs.json"
                path.write_text(json.dumps({"records": [row]}), encoding="utf-8")
                pack(path, {key: tasks[key]}, root / "packed" / run)
            cache = Inputs(root, tasks, runs)
            try:
                predictions = {}
                for group in GROUPS:
                    self.assertTrue(all(r["group"] != group for r in cache.subset(group, True)))
                    train_fold(cache, group, root, device, epochs=1, batch_size=2)
                    pred = predict_group(cache, root, group, device, batch_size=2)
                    self.assertEqual(len(pred), 1)
                    self.assertTrue(next(iter(pred)).startswith(group + "/"))
                    predictions.update(pred)
                metrics = score(tasks, predictions)["metrics"]
                self.assertEqual(metrics["output_3d_count"], 3)
                predictions.popitem()
                metrics = score(tasks, predictions)["metrics"]
                self.assertEqual(metrics["tasks_with_2d_GT"], 3)
                self.assertAlmostEqual(metrics["output_3d_rate"], 2/3)
            finally:
                cache.arrays.clear()


if __name__ == "__main__":
    unittest.main()
