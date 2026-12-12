"""Run the released M2GTE selector on variable-length candidate sets."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from m2gte import CandidateTransformer

OPTIONS = dict(feature_dim=384, hidden=128, layers=3, heads=4, ffn=256, dropout=0.1)


class Buckets:
    def __init__(self, rows, size, seed, shuffle):
        self.rows, self.size, self.seed, self.shuffle = rows, size, seed, shuffle
        self.epoch = 0

    def __len__(self):
        return (len(self.rows) + self.size - 1) // self.size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        ids = np.arange(len(self.rows))
        if self.shuffle:
            rng.shuffle(ids)
        batches = []
        window = 40 * self.size
        for start in range(0, len(ids), window):
            block = sorted(ids[start:start + window], key=lambda i: self.rows[i]["count"])
            batches.extend(block[i:i + self.size] for i in range(0, len(block), self.size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


def loader(cache, rows, batch_size, device, seed=0, training=False):
    sampler = Buckets(rows, batch_size, seed, training)

    def collate(items):
        shape = (len(items), max(row["count"] for row in items))
        points = torch.zeros(*shape, 3)
        features = torch.zeros(*shape, 384)
        mask = torch.zeros(*shape, dtype=torch.bool)
        for i, row in enumerate(items):
            xyz, desc = cache.sample(row)
            n = len(xyz)
            points[i, :n] = torch.from_numpy(xyz.copy())
            features[i, :n] = torch.from_numpy(desc.astype(np.float32))
            mask[i, :n] = True
        return points, features, mask, items

    return DataLoader(rows, batch_sampler=sampler, collate_fn=collate,
                      num_workers=0, pin_memory=device.type == "cuda")


def labels(tasks, rows, device):
    targets, directions, ranges = [], [], []
    for row in rows:
        gt = tasks[row["key"]]
        rot = np.asarray(row["rotation"])
        targets.append(rot @ (np.asarray(gt["target_vehicle"]) - row["origin"]))
        directions.append(rot @ gt["gt_direction"])
        ranges.append(gt["gt_range_m"])
    return tuple(torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device)
                 for values in (targets, directions, ranges))


def load_selector(directory, group, device):
    path = Path(directory) / (group + ".pt")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["heldout_group"] != group:
        raise ValueError(f"Wrong held-out group in {path}")
    opts = dict(payload["model_options"])
    if opts.pop("position_encoding", "direction_log_balanced_v1") != "direction_log_balanced_v1":
        raise ValueError(f"Incompatible position encoding in {path}")
    model = CandidateTransformer(**opts)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_group(cache, directory, group, device, batch_size):
    model = load_selector(directory, group, device)
    rows = cache.subset(group, train=False)
    predictions = {}
    for xyz, feat, mask, batch in loader(cache, rows, batch_size, device):
        result = model(xyz.to(device), feat.to(device), mask.to(device))
        for row, local in zip(batch, result["point"].cpu().numpy()):
            point = row["origin"] + local.astype(float) @ np.asarray(row["rotation"])
            predictions[row["key"]] = [row["origin"], point.tolist()]
    return predictions
