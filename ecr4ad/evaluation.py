import csv
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .config import Config
from .data import dataset_source, describe, make_loader
from .model import ReconstructionModel
from .optimization import configure_reference_math
from .runtime import load_checkpoint, read_json, save_json
from .scoring import Scorer, infer, score_batch, summarize, uses_fp16


def load_run(run_dir, device):
    saved = read_json(run_dir / "config.json")
    config = Config.from_dict(saved["config"])
    if config.training.optimizer == "stable_adamw":
        configure_reference_math()
    model = ReconstructionModel(config.model, pretrained=False)
    model.encoder.load_state_dict(load_checkpoint(run_dir / "encoder.pt"), strict=True)
    best = load_checkpoint(run_dir / "best.pt")
    model.head.load_state_dict(best["head"], strict=True)
    return config, model.to(device).eval(), best


def load_split(run_dir, config, model, split, device, data_root=None):
    if data_root is not None:
        config.data.root = str(data_root)
    root, source = dataset_source(config.data)
    dataset = source.dataset(root, split, model.encoder.image_spec.transform())
    if split == "validation":
        expected = read_json(run_dir / "splits.json")[split]
        if expected != [list(record) for record in describe(dataset)]:
            raise ValueError("The current validation split differs from the recorded split.")
    return make_loader(dataset, config.training, config.data, device)


@torch.no_grad()
def profile(model, scorer, loader, config, device, fp16):
    images = next(iter(loader))[0].to(device)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        score_batch(model, scorer, images[:1], fp16)
    flops = counter.get_total_flops()
    if not flops:
        raise RuntimeError("PyTorch did not count operations for this model.")

    for _ in range(3):
        score_batch(model, scorer, images, fp16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    repeats = 12
    for _ in range(repeats):
        score_batch(model, scorer, images, fp16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "flops_per_image": flops,
        "mac_equivalents_per_image": flops // 2,
        "inference_images_per_second": len(images) * repeats / (time.perf_counter() - start),
        "profile_batch_size": len(images),
        "profile_precision": "fp16" if fp16 else "fp32",
        "profile_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
    }


def evaluate(run_dir, split, device, data_root=None, skip_profile=False):
    config, model, best = load_run(run_dir, device)
    loader = load_split(run_dir, config, model, split, device, data_root)
    fp16 = uses_fp16(config.training, device)
    scorer = Scorer(config.scoring).to(device)
    scores = infer(model, scorer, loader, device, fp16)
    metrics = summarize(scores, best["threshold"])
    metrics.update({"split": split, "checkpoint_epoch": best["epoch"]})
    if not skip_profile:
        metrics.update(profile(model, scorer, loader, config, device, fp16))
    output = run_dir / split
    output.mkdir(exist_ok=True)
    save_json(output / "metrics.json", metrics)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "label", "score", "prediction", "group"])
        groups = loader.dataset.groups
        if groups is None:
            groups = [""] * len(scores.labels)
        for sample, label, score, group in zip(loader.dataset.ids, scores.labels, scores.values, groups):
            writer.writerow([sample, label, score, int(score >= best["threshold"]), group])
    return metrics

