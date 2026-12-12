"""Train a fresh M2GTE selector for each identity-disjoint M2Gaze fold."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from benchmark.cache import Inputs
from benchmark.data import DATA, GROUPS, WORK, load_tasks
from benchmark.selector import OPTIONS, labels, loader
from m2gte import CandidateTransformer, m2gte_loss


def train_fold(cache, group, output, device, epochs=30, batch_size=64):
    seed = 17 + GROUPS.index(group)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = cache.subset(group, train=True)
    test_subjects = {t["subject"] for t in cache.tasks.values() if t["group"] == group}
    train_subjects = {cache.tasks[r["key"]]["subject"] for r in train}
    if test_subjects & train_subjects or {r["group"] for r in train} != set(GROUPS) - {group}:
        raise ValueError("Invalid identity split")
    model = CandidateTransformer(**OPTIONS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01,
                                  fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    batches = loader(cache, train, batch_size, device, seed, training=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    print(f"Hold out {group}, training on {len(train)} events, seed {seed}", flush=True)
    for epoch in range(epochs):
        model.train()
        batches.batch_sampler.epoch = epoch
        lr = optimizer.param_groups[0]["lr"]
        sums = torch.zeros(3, device=device)
        for xyz, features, mask, rows in batches:
            xyz, features, mask = (x.to(device, non_blocking=True) for x in (xyz, features, mask))
            target, direction, distance = labels(cache.tasks, rows, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xyz, features, mask)["logits"]
            loss = m2gte_loss(logits, xyz, target, mask, gt_range=distance,
                              gt_direction_local=direction)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            sums += len(rows) * torch.stack([loss[k].detach() for k in ("total", "risk", "gcd")])
        schedule.step()
        total, risk, gcd = (sums / len(train)).tolist()
        history.append(dict(epoch=epoch + 1, lr=lr, total=total, risk=risk, gcd=gcd))
        (output / f"{group}.json").write_text(json.dumps(history, indent=2, allow_nan=False),
                                             encoding="utf-8")
        print(f"{group}  epoch {epoch+1}/{epochs}  loss {total:.6f}", flush=True)
    path = output / f"{group}.pt"
    torch.save(dict(model=model.state_dict(), model_options=OPTIONS, epoch=epochs,
                    heldout_group=group, seed=seed, batch_size=batch_size,
                    train_size=len(train)), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--fold", choices=GROUPS, help="Train only one held-out group")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    groups = [args.fold] if args.fold else GROUPS
    if args.output.resolve() == (Path(__file__).resolve().parent / "pretrained"):
        parser.error("Choose a separate output directory for new weights.")
    if any((args.output / (g + ".pt")).exists() for g in groups):
        parser.error("A checkpoint already exists. Select a fresh --output directory.")
    tasks = load_tasks(args.data_root)
    cache = Inputs(args.work_dir, tasks)
    for group in groups:
        print(train_fold(cache, group, args.output, device, args.epochs, args.batch_size))


if __name__ == "__main__":
    main()
