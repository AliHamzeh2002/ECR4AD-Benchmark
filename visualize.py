import argparse
from pathlib import Path

from ecr4ad.diagnostics import plot_training_curves, visualize
from ecr4ad.runtime import read_json, select_device


def main():
    parser = argparse.ArgumentParser(description="Plot training curves or visualize saved model predictions.")
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("validation", "test"))
    mode.add_argument("--history-only", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.history_only:
        output = args.run_dir / "plots"
        plot_training_curves(read_json(args.run_dir / "history.json"), output)
        print(output)
    else:
        print(visualize(args.run_dir, args.split, select_device(args.device), args.data_root))


if __name__ == "__main__":
    main()

