"""Prepare M2Gaze one run at a time, resuming from completed per-run indexes."""

import argparse
from pathlib import Path

from benchmark.cache import pack
from benchmark.data import DATA, HERE, RUNS, WORK, read_gzip, read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--weights", type=Path, default=Path("../weights"))
    parser.add_argument("--unigaze-repo", type=Path, default=Path("../UniGaze"))
    parser.add_argument("--moge-repo", type=Path, default=Path("../MoGe"))
    parser.add_argument("--gaze-python", type=Path, default=Path(".venv-gaze/bin/python"))
    parser.add_argument("--runs", nargs="+", default=RUNS, help="Subset, e.g. group_01/run_01")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--manifest", type=Path,
                        help="Pack a single existing preparation, including its perception directory")
    args = parser.parse_args()
    if not set(args.runs).issubset(RUNS):
        parser.error("Unknown run. Use group_01/run_01 through group_03/run_20.")
    if args.manifest and len(args.runs) != 1:
        parser.error("--manifest requires exactly one --runs entry")
    choices = read_gzip(HERE / "cameras.json.gz")
    for run in args.runs:
        dest = args.work_dir / "packed" / run
        if (dest / "index.json").exists():
            print(f"{run} already packed", flush=True)
            continue
        if args.manifest:
            manifest = args.manifest
        else:
            from m2gte.perception.pipeline import prepare

            if not (args.data_root / run / "images").is_dir():
                raise FileNotFoundError(f"Extract the M2Gaze archives under {args.data_root} first.")
            manifest = prepare(
                args.data_root, args.work_dir / "rgb", args.weights,
                args.unigaze_repo, args.moge_repo, gaze_python=args.gaze_python,
                runs=[run], threads=args.threads,
            )
        # No annotations enter the RGB pipeline. Attach labels only after inputs are fixed.
        events = read_run(args.data_root, run, choices)
        tasks = {t["key"]: t for t in events}
        count = pack(manifest, tasks, dest)
        print(f"{run}  {count}/{len(events)} usable events  {dest}", flush=True)


if __name__ == "__main__":
    main()
