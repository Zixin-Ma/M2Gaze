"""Command-line entry points for M2GTE perception and candidate preparation."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(
        prog="python -m m2gte.perception",
        description="Run M2GTE on a synthetic scene or process calibrated RGB captures.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "demo", help="run candidate construction and scoring on synthetic inputs (CPU)"
    )

    prepare = commands.add_parser(
        "prepare", help="prepare selector inputs from synchronized RGB"
    )
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--work-dir", type=Path, required=True)
    prepare.add_argument("--weights", type=Path, required=True)
    prepare.add_argument("--unigaze-repo", type=Path, required=True)
    prepare.add_argument("--moge-repo", type=Path, required=True)
    prepare.add_argument(
        "--gaze-python",
        type=Path,
        required=True,
        help="Python executable from the UniGaze environment",
    )
    prepare.add_argument("--device", default="cuda")
    prepare.add_argument("--threads", type=int, default=4)
    prepare.add_argument("--runs", nargs="+", metavar="GROUP/RUN")

    predict = commands.add_parser(
        "predict", help="score prepared inputs with an M2GTE checkpoint"
    )
    predict.add_argument("--manifest", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if args.command == "prepare":
        from m2gte.perception.pipeline import prepare

        path = prepare(
            args.data_root,
            args.work_dir,
            args.weights,
            args.unigaze_repo,
            args.moge_repo,
            gaze_python=args.gaze_python,
            device=args.device,
            runs=args.runs,
            threads=args.threads,
        )
        print(path)
    elif args.command == "predict":
        from m2gte.perception.pipeline import predict

        print(predict(args.manifest, args.checkpoint, args.output, device=args.device))
    else:
        from m2gte.perception.demo import demo

        demo()


if __name__ == "__main__":
    main()
