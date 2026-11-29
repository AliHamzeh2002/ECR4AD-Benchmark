import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import torch

from .evaluation import load_run, load_split
from .runtime import read_json
from .scoring import Scorer, infer, score_batch, uses_fp16


def _plot_epoch_series(history, key, ylabel, output, checkpoint_epoch=None):
    epochs, values = zip(*[(row["epoch"], row[key]) for row in history if key in row])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    ax.plot(epochs, values, color="#215a91", linewidth=1.4,
            marker="." if len(epochs) == 1 else None, markersize=4)
    ax.set(xlabel="Epoch", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color="#e0e5eb", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if key == "val_auroc":
        low, high = min(values), max(values)
        padding = max(0.005, (high - low) * 0.12)
        ax.set_ylim(max(0, low - padding), min(1, high + padding))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        if checkpoint_epoch is not None:
            ax.axvline(checkpoint_epoch, color="#67717b", linewidth=0.9, linestyle="--",
                       label=f"Selected epoch {checkpoint_epoch}")
            ax.legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_history(history, output, checkpoint_epoch=None):
    trained = [row for row in history if row["epoch"] > 0 and "val_auroc" in row]
    if not trained:
        raise ValueError("No trained epochs are available to plot.")
    if checkpoint_epoch is None:
        checkpoint_epoch = max(trained, key=lambda row: row["val_auroc"])["epoch"]
    _plot_epoch_series(trained, "val_auroc", "Validation AUROC", output, checkpoint_epoch)


def plot_training_curves(history, output, checkpoint_epoch=None):
    output.mkdir(parents=True, exist_ok=True)
    plot_history(history, output / "validation_auroc.png", checkpoint_epoch)
    if any("train_loss" in row for row in history):
        _plot_epoch_series(history, "train_loss", "Training loss", output / "training_loss.png")


def _score_histogram(ax, scores, lower, upper, bins):
    edges = np.linspace(lower, upper if upper > lower else lower + 1e-8, bins + 1)
    for label, name in ((0, "Normal"), (1, "Abnormal")):
        ax.hist(scores.values[scores.labels == label], bins=edges, alpha=0.55, label=name)
    ax.set(xlabel="Anomaly score", ylabel="Images")


def plot_scores(scores, threshold, groups, output):
    if groups is None:
        values = scores.values
        lower, upper = float(values.min()), float(values.max())
        main_upper = max(threshold, lower + 1.5 * (np.quantile(values, 0.995) - lower))
        tail = values[values > main_upper]
        if 0 < tail.size <= 0.01 * values.size and upper - lower > 4 * (main_upper - lower):
            fig, (ax, ax_tail) = plt.subplots(1, 2, figsize=(7, 4), layout="constrained",
                                             width_ratios=(2.4, 1))
            _score_histogram(ax, scores, lower, main_upper, 25)
            ax.set_title(f"Main range ({values.size - tail.size:,} images)", fontsize=10)
            _score_histogram(ax_tail, scores, float(tail.min()), upper, 12)
            ax_tail.set_title(f"Higher scores ({tail.size:,} images)", fontsize=10)
            ax_tail.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            _score_histogram(ax, scores, lower, upper, 25)
        ax.axvline(threshold, color="black", linestyle="--", label="Normal validation threshold")
        ax.legend(fontsize="small")
    else:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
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
    plot_training_curves(read_json(run_dir / "history.json"), output, best["epoch"])
    plot_scores(scores, best["threshold"], loader.dataset.groups, output / "score_distribution.png")
    plot_heatmaps(model, scorer, loader.dataset, scores, best["threshold"], fp16, device, output / "heatmaps.png")
    return output

