import argparse
import json
from pathlib import Path

from ecr4ad.evaluation import evaluate
from ecr4ad.runtime import select_device


def main():
    parser = argparse.ArgumentParser(description="Score a saved checkpoint using its calibrated threshold.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-profile", action="store_true")
    args = parser.parse_args()
    metrics = evaluate(args.run_dir, args.split, select_device(args.device), args.data_root, args.skip_profile)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

