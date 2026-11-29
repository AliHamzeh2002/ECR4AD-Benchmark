import math
from itertools import islice
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from .config import Config
from .data import dataset_source, describe, make_loader
from .mnist import mnist_training_fingerprint
from .model import ReconstructionModel, reconstruction_loss
from .optimization import StableAdamW, configure_reference_math, initialize_reconstruction
from .runtime import load_checkpoint, read_json, save_checkpoint, save_json, seed_all
from .scoring import Scorer, calibrate, infer, summarize, uses_fp16


def learning_rate(training, step, total):
    if training.optimizer == "stable_adamw":
        if step >= total:
            return training.min_learning_rate
        warmup = training.warmup_steps
        if step < warmup:
            return training.learning_rate * (step / max(1, warmup - 1))
        progress = (step - warmup) / (total - warmup)
        return training.min_learning_rate + 0.5 * (training.learning_rate - training.min_learning_rate) * (
            1 + math.cos(math.pi * progress)
        )
    warmup = min(training.warmup_steps, total - 1)
    if step < warmup:
        return training.learning_rate * (step + 1) / (warmup + 1)
    progress = (step - warmup) / max(1, total - warmup - 1)
    return training.min_learning_rate + (training.learning_rate - training.min_learning_rate) * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(model, loader, optimizer, scaler, parameters, training, steps, total_steps, device):
    model.train()
    batch_limit = min(len(loader), training.max_train_batches or len(loader))
    optimizer.zero_grad(set_to_none=True)
    images_seen, loss_sum = 0, 0.0
    start = time.perf_counter()
    for index, (images, labels, _) in enumerate(islice(loader, batch_limit)):
        if labels.count_nonzero().item():
            raise RuntimeError("Training received an abnormal sample.")
        group_start = index - index % training.accumulation_steps
        group_size = min(training.accumulation_steps, batch_limit - group_start)
        if index == group_start:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(training, steps, total_steps)
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            targets, predictions = model(images)
            loss = reconstruction_loss(targets, predictions, steps, training)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite training loss in batch {index + 1}.")
        scaler.scale(loss / group_size).backward()
        if index + 1 == group_start + group_size:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, training.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
        images_seen += len(images)
        loss_sum += value * len(images)
        if (index + 1) % 100 == 0 or index + 1 == batch_limit:
            print(f"  Batch {index + 1}/{batch_limit} | loss {loss_sum / images_seen:.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return steps, {"train_loss": loss_sum / images_seen, "train_images": images_seen, "train_seconds": time.perf_counter() - start}


def train(config, experiment, run_dir, device, resume=False):
    reference_optimization = config.training.optimizer == "stable_adamw"
    if reference_optimization:
        configure_reference_math()
    seed_all(config.training.seed)
    if resume and not (run_dir / "last.pt").is_file():
        raise FileNotFoundError(f"No resumable checkpoint in {run_dir}.")
    if not resume and run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    root, source = dataset_source(config.data)
    config.data.root = str(root)
    previous = None
    if resume:
        previous = read_json(run_dir / "config.json")
        saved_config = Config.from_dict(previous["config"]).to_dict()
        current = config.to_dict()
        for key in ("root", "download_if_missing", "workers"):
            current["data"][key] = saved_config["data"][key]
        current["model"]["weights"] = saved_config["model"]["weights"]
        if previous["experiment"] != experiment or saved_config != current:
            raise ValueError("Resume requires the original experiment and training settings.")
    model = ReconstructionModel(config.model, pretrained=not resume)
    if resume:
        model.encoder.load_state_dict(load_checkpoint(run_dir / "encoder.pt"), strict=True)
    elif config.model.backbone == "mnist_mae":
        if config.data.name != "mnist" or model.encoder.training_fingerprint != mnist_training_fingerprint(root):
            raise ValueError("The MAE checkpoint must be pretrained on the same normal MNIST training split.")
    model.to(device)
    if reference_optimization and not resume:
        initialize_reconstruction(model.head)
    transform = model.encoder.image_spec.transform()
    training_set = source.dataset(root, "train", transform)
    validation_set = source.dataset(root, "validation", transform)
    if set(training_set.labels) != {0} or set(validation_set.labels) != {0, 1}:
        raise ValueError("Expected normal-only training and mixed validation splits.")
    if set(training_set.ids).intersection(validation_set.ids):
        raise ValueError("Training and validation samples must be disjoint.")
    split_records = {"train": describe(training_set), "validation": describe(validation_set)}
    calibration_set = None
    if source.calibration_split is not None:
        calibration_set = source.dataset(root, source.calibration_split, transform)
        if set(calibration_set.labels) != {0}:
            raise ValueError("Calibration requires a normal-only dataset.")
        calibration_ids = set(calibration_set.ids)
        if calibration_ids.intersection(training_set.ids) or calibration_ids.intersection(validation_set.ids):
            raise ValueError("Dedicated calibration must be disjoint from training and validation.")
        split_records["calibration"] = describe(calibration_set)
    if resume:
        expected = read_json(run_dir / "splits.json")
        if any(expected[split] != [list(record) for record in records] for split, records in split_records.items()):
            raise ValueError("Training or validation sample IDs changed since the saved run.")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "config.json", {"experiment": experiment, "config": config.to_dict()})
        save_json(run_dir / "splits.json", split_records)
        save_checkpoint(run_dir / "encoder.pt", model.encoder.state_dict())

    train_settings = config.training
    fp16 = uses_fp16(train_settings, device)
    scorer = Scorer(config.scoring).to(device)
    validation_loader = make_loader(validation_set, train_settings, config.data, device)
    calibration_loader = None
    if calibration_set is not None:
        calibration_loader = make_loader(calibration_set, train_settings, config.data, device)
    parameters = [parameter for parameter in model.head.parameters() if parameter.requires_grad]
    optimizer_type = StableAdamW if reference_optimization else torch.optim.AdamW
    optimizer = optimizer_type(parameters, lr=train_settings.learning_rate, weight_decay=train_settings.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    batches_per_epoch = math.ceil(len(training_set) / train_settings.batch_size)
    batches_per_epoch = min(batches_per_epoch, train_settings.max_train_batches or batches_per_epoch)
    total_steps = math.ceil(batches_per_epoch / train_settings.accumulation_steps) * train_settings.epochs

    start_epoch, steps, history, best_auc = 1, 0, [], -1.0
    if resume:
        last = load_checkpoint(run_dir / "last.pt")
        model.head.load_state_dict(last["head"], strict=True)
        optimizer.load_state_dict(last["optimizer"])
        if fp16 and last["scaler"]:
            scaler.load_state_dict(last["scaler"])
        start_epoch, steps, history, best_auc = last["epoch"] + 1, last["steps"], last["history"], last["best_auc"]
        history = [row for row in history if row["epoch"] > 0]

    split_info = (f"{len(training_set)} training normals | "
                  f"{validation_set.labels.count(0)} normal / {validation_set.labels.count(1)} abnormal validation")
    if calibration_set is not None:
        split_info += f" | {len(calibration_set)} calibration normals"
    print(f"{experiment} on {device} | {split_info} | {'fp16' if fp16 else 'fp32'}", flush=True)
    for epoch in range(start_epoch, train_settings.epochs + 1):
        epoch_seed = train_settings.seed + epoch - 1
        seed_all(epoch_seed)
        loader = make_loader(training_set, train_settings, config.data, device, shuffle=True, seed=epoch_seed)
        print(f"Epoch {epoch}/{train_settings.epochs}", flush=True)
        steps, row = train_epoch(model, loader, optimizer, scaler, parameters, train_settings, steps, total_steps, device)
        scores = infer(model, scorer, validation_loader, device, fp16)
        auc = float(roc_auc_score(scores.labels, scores.values))
        history.append({"epoch": epoch, "val_auroc": auc, **row})
        if auc > best_auc:
            best_auc = auc
            calibration_scores = scores
            if calibration_loader is not None:
                calibration_scores = infer(model, scorer, calibration_loader, device, fp16)
            threshold = calibrate(calibration_scores, config.scoring.calibration_percentile)
            metrics = summarize(scores, threshold)
            save_checkpoint(run_dir / "best.pt", {
                "epoch": epoch, "head": model.head.state_dict(), "threshold": threshold, "validation": metrics,
            })
            np.save(run_dir / "best_validation_scores.npy", scores.values)
            if calibration_loader is not None:
                np.save(run_dir / "best_calibration_scores.npy", calibration_scores.values)
        save_checkpoint(run_dir / "last.pt", {
            "epoch": epoch, "steps": steps, "head": model.head.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "history": history, "best_auc": best_auc,
        })
        save_json(run_dir / "history.json", history)
        print(f"  Validation AUROC {auc:.4f} | training {row['train_seconds']:.1f}s", flush=True)
    save_json(run_dir / "history.json", history)
    best = load_checkpoint(run_dir / "best.pt")
    print(f"Best epoch {best['epoch']} | validation AUROC {best_auc:.4f} | threshold {best['threshold']:.6f}")
    return best

