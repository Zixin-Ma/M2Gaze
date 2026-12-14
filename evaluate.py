"""Score M2GTE on the three held-out M2Gaze groups, including missing predictions."""

import argparse
import gzip
import json
from pathlib import Path

from benchmark.data import DATA, GROUPS, HERE, WORK, load_tasks, read_gzip
from benchmark.metrics import evaluate


def score(tasks, predictions):
    points = []
    for key, (origin, point) in predictions.items():
        task = tasks[key]
        task["origin"] = origin
        points.append(dict(key=key, heldout_group=task["group"], pred_vehicle=point))
    result = evaluate(list(tasks.values()), point_predictions=points)
    result.pop("records")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true",
                      help="Re-score saved held-out predictions without running a model")
    mode.add_argument("--checkpoints", type=Path, default=Path("checkpoints"),
                      help="Folder with group_01.pt through group_03.pt (default: checkpoints/)")
    parser.add_argument("--output", type=Path, help="JSON report path")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", help="Inference device (default: CUDA if available)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not args.replay:
        missing = [f"{g}.pt" for g in GROUPS if not (args.checkpoints / f"{g}.pt").is_file()]
        if missing:
            parser.error(f"Missing {', '.join(missing)} in {args.checkpoints}. "
                         "Run python train.py or specify --checkpoints DIR.")
    tasks = load_tasks(args.data_root)
    if args.replay:
        mode_name = "replay"
        predictions = read_gzip(HERE / "predictions.json.gz")
        if len(predictions) != 19785:
            raise ValueError("Incomplete reference prediction file")
    else:
        import torch
        from benchmark.cache import Inputs
        from benchmark.selector import predict_group

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        folder = args.checkpoints
        mode_name = "custom"
        cache = Inputs(args.work_dir, tasks)
        predictions = {}
        for group in GROUPS:
            print(f"Predicting {group} using {folder / (group + '.pt')}", flush=True)
            predictions.update(predict_group(cache, folder, group, device, args.batch_size))
    result = score(tasks, predictions)
    result["mode"] = mode_name
    path = args.output or args.work_dir / (mode_name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.replay:
        with gzip.open(path.with_suffix(".predictions.json.gz"), "wt", encoding="utf-8") as f:
            json.dump(predictions, f, allow_nan=False)
    m = result["metrics"]
    print(f"{mode_name} | {m['tasks']} events | {m['tasks_with_2d_GT']} fixed 2D views")
    for key in ("relative_2d_mvgt", "relative_3d", "gaze_angle_deg"):
        d = m[key]
        if d["count"]:
            print(f"{key:18} mean {d['mean']:.3f}  median {d['median']:.3f}  n={d['count']}")
        else:
            print(f"{key:18} no valid predictions")
    print(f"IFR {m['in_image_2d_rate']:.1%}  OR {m['output_3d_rate']:.1%}")
    print(path)


if __name__ == "__main__":
    main()
