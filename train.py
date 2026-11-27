import argparse
from pathlib import Path

from filelock import FileLock

from ecr4ad.config import Config, load_config
from ecr4ad.runtime import read_json, select_device
from ecr4ad.training import train


def main():
    parser = argparse.ArgumentParser(description="Train a normal-only reconstruction model.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experiment")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root")
    parser.add_argument("--download-bmad", action="store_true", default=None)
    parser.add_argument("--encoder-weights")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    sections = {
        "data": {"root": args.data_root, "download_if_missing": args.download_bmad, "workers": args.workers},
        "model": {"weights": args.encoder_weights},
        "training": {"epochs": args.epochs, "max_train_batches": args.max_train_batches,
                     "batch_size": args.batch_size, "seed": args.seed},
    }
    overrides = {section: {key: value for key, value in values.items() if value is not None}
                 for section, values in sections.items()}
    run_dir = args.run_dir.resolve()
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir) + ".train.lock", timeout=0):
        if args.resume and args.config is None:
            saved = read_json(run_dir / "config.json")
            experiment = args.experiment or saved["experiment"]
            for section, values in overrides.items():
                saved["config"][section].update(values)
            config = Config.from_dict(saved["config"])
        else:
            experiment = args.experiment or "pilot"
            config = load_config(args.config or Path("configs/bmad.yaml"), experiment, overrides)
        train(config, experiment, run_dir, select_device(args.device), resume=args.resume)


if __name__ == "__main__":
    main()

