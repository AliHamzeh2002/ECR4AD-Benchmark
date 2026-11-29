import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluation import load_run, load_split
from .runtime import read_json
from .scoring import Scorer, infer, score_batch, uses_fp16


def plot_history(history, output):
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    ax.plot([row["epoch"] for row in history], [row["val_auroc"] for row in history], marker="o")
    ax.set(xlabel="Epoch", ylabel="Validation AUROC", title="Validation AUROC by epoch", ylim=(0, 1))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_scores(scores, threshold, groups, output):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    if groups is None:
        bins = np.linspace(float(scores.values.min()), float(scores.values.max()) + 1e-8, 26)
        ax.hist(scores.values[scores.labels == 0], bins=bins, alpha=0.55, label="Normal")
        ax.hist(scores.values[scores.labels == 1], bins=bins, alpha=0.55, label="Abnormal")
        ax.axvline(threshold, color="black", linestyle="--", label="Normal validation threshold")
        ax.set(xlabel="Anomaly score", ylabel="Images")
        ax.legend()
    else:
        groups = np.asarray(groups)
        levels = sorted(set(groups))
        ax.boxplot([scores.values[groups == level] for level in levels])
        ax.set_xticks(np.arange(1, len(levels) + 1), levels)
        ax.axhline(threshold, color="black", linestyle="--")
        ax.set(xlabel="Digit", ylabel="Anomaly score")
    fig.savefig(output, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def plot_heatmaps(model, scorer, dataset, scores, threshold, fp16, device, output, examples=3):
    predicted = scores.values >= threshold
    outcomes = (("True positive", 1, True), ("True negative", 0, False),
                ("False positive", 0, True), ("False negative", 1, False))
    fig, axes = plt.subplots(len(outcomes), examples, figsize=(3.0 * examples, 10), squeeze=False, layout="constrained")
    indices_by_row = []
    for _, label, positive in outcomes:
        candidates = np.flatnonzero((scores.labels == label) & (predicted == positive))
        ordered = candidates[np.argsort(scores.values[candidates], kind="stable")]
        if positive:
            ordered = ordered[::-1]
        indices_by_row.append(ordered[:examples].tolist())

    selected = [index for row in indices_by_row for index in row]
    pixels = torch.stack([dataset[index][0] for index in selected])
    maps = []
    for batch in pixels.split(4):
        _, batch_maps = score_batch(model, scorer, batch.to(device), fp16)
        maps.extend(batch_maps.cpu().numpy())
    maps = dict(zip(selected, maps))
    vmax = max(max(float(heatmap.max()) for heatmap in maps.values()), 1e-8)
    image_spec = model.encoder.image_spec
    pixels = dict(zip(selected, pixels))
    for row, ((name, _, _), indices) in enumerate(zip(outcomes, indices_by_row)):
        for col, ax in enumerate(axes[row]):
            ax.axis("off")
            if col >= len(indices):
                if col == 0:
                    ax.set_title(name)
                    ax.text(0.5, 0.5, "No examples at this threshold", ha="center", va="center", transform=ax.transAxes)
                continue
            index = indices[col]
            image = image_spec.unnormalize(pixels[index])
            ax.imshow(image[0], cmap="gray") if image.shape[0] == 1 else ax.imshow(image.permute(1, 2, 0))
            overlay = ax.imshow(maps[index], alpha=0.52, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(f"{name} | {scores.values[index]:.3f}")
    fig.colorbar(overlay, ax=axes, label="Cosine reconstruction error", shrink=0.7)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def visualize(run_dir, split, device, data_root=None):
    config, model, best = load_run(run_dir, device)
    loader = load_split(run_dir, config, model, split, device, data_root)
    fp16 = uses_fp16(config.training, device)
    scorer = Scorer(config.scoring).to(device)
    scores = infer(model, scorer, loader, device, fp16)
    output = run_dir / split
    output.mkdir(exist_ok=True)
    plot_history(read_json(run_dir / "history.json"), output / "validation_auroc.png")
    plot_scores(scores, best["threshold"], loader.dataset.groups, output / "score_distribution.png")
    plot_heatmaps(model, scorer, loader.dataset, scores, best["threshold"], fp16, device, output / "heatmaps.png")
    return output

