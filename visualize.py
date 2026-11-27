import argparse
from pathlib import Path

from ecr4ad.diagnostics import visualize
from ecr4ad.runtime import select_device


def main():
    parser = argparse.ArgumentParser(description="Plot score distributions, heatmaps, and validation AUROC.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(visualize(args.run_dir, args.split, select_device(args.device), args.data_root))


if __name__ == "__main__":
    main()

