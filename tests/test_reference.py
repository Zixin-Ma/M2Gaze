"""Small CPU checks using generated inputs and untrained weights."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from m2gte import CandidateTransformer, m2gte_loss
from m2gte.perception.pipeline import predict


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        # Keep these tests independent of model weights and global torch seeds.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.model = CandidateTransformer().eval()
        self.points = torch.tensor([[[0.0, 0.0, 2.0], [0.2, 0.0, 4.0]]])
        self.features = torch.zeros(1, 2, 384)

    def test_mask_excludes_padding(self):
        mask = torch.tensor([[True, False]])
        self.points[0, 1] = torch.nan
        self.features[0, 1] = torch.nan
        with torch.inference_mode():
            result = self.model(self.points, self.features, mask)
        torch.testing.assert_close(result["point"], self.points[:, 0])
        torch.testing.assert_close(result["probability"], torch.tensor([[1.0, 0.0]]))

    def test_loss_and_backward(self):
        mask = torch.tensor([[True, True]])
        result = self.model(self.points, self.features, mask)
        losses = m2gte_loss(
            result["logits"], self.points, self.points[:, 0], mask,
            gt_range=torch.tensor([2.0]),
            gt_direction_local=torch.tensor([[0.0, 0.0, 1.0]]),
        )
        self.assertGreater(losses["pairs"].item(), 0)
        self.assertTrue(torch.isfinite(losses["total"]).item())
        losses["total"].backward()
        self.assertIsNotNone(self.model.query.weight.grad)
        for p in self.model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_prediction_and_projection(self):
        camera = {
            "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            "T": np.eye(4).tolist(),
            "width": 640,
            "height": 480,
        }
        run = "group_01/run_01"
        records = [
            dict(frame=f"{run}/000001", track="person", status="ok", input="one.npz"),
            dict(frame=f"{run}/000002", track=None, status="no_person"),
            dict(frame=f"{run}/000003", track="person", status="no_candidates"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "mock.pt"
            torch.save({"model_options": {}, "model": self.model.state_dict()}, checkpoint)
            np.savez(
                root / "one.npz",
                points=self.points[0].numpy(),
                features=self.features[0].numpy().astype(np.float16),
                origin=np.array([0.1, 0.0, 0.0]),
                rotation=np.eye(3),
                semantic_valid=np.ones(2, dtype=bool),
                semantic_support=np.ones(2, dtype=np.uint16),
            )
            manifest = root / "inputs.json"
            payload = {"cameras": {run: {"V1": camera}}, "records": records}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            output = predict(manifest, checkpoint, root / "predictions.json")
            rows = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(rows[1:], records[1:])
        i = rows[0]["candidate_index"]
        self.assertIn(i, (0, 1))
        expected_point = [[0.1, 0.0, 2.0], [0.3, 0.0, 4.0]][i]
        expected_pixel = [[345.0, 240.0], [357.5, 240.0]][i]
        np.testing.assert_allclose(rows[0]["target_vehicle_m"], expected_point, atol=1e-6)
        np.testing.assert_allclose(rows[0]["projections_px"]["V1"], expected_pixel, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
