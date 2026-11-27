from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F


class Scorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_fraction = config.top_fraction
        kernel = None
        if config.smoothing_sigma:
            offsets = torch.arange(-2, 3, dtype=torch.float32)
            gaussian = torch.exp(-offsets.square() / (2 * config.smoothing_sigma**2))
            gaussian /= gaussian.sum()
            kernel = torch.outer(gaussian, gaussian)[None, None]
        self.register_buffer("kernel", kernel)

    def forward(self, targets, predictions, grid_shape, image_shape):
        errors = [1 - F.cosine_similarity(t.float(), p.float(), dim=-1) for t, p in zip(targets, predictions)]
        maps = torch.stack(errors).mean(0).reshape(-1, 1, *grid_shape)
        maps = F.interpolate(maps, size=image_shape, mode="bilinear", align_corners=True)
        if self.kernel is not None:
            maps = F.conv2d(F.pad(maps, (2, 2, 2, 2), mode="reflect"), self.kernel)
        flat = maps.flatten(1)
        top_count = max(1, int(flat.shape[1] * self.top_fraction))
        return flat.topk(top_count, dim=1).values.mean(dim=1), maps[:, 0]


@dataclass
class Scores:
    labels: np.ndarray
    values: np.ndarray


def uses_fp16(training, device):
    return training.precision == "fp16" and device.type == "cuda"


def score_batch(model, scorer, images, fp16):
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=fp16):
        targets, predictions = model(images)
    return scorer(targets, predictions, model.encoder.grid_shape, images.shape[-2:])


@torch.inference_mode()
def infer(model, scorer, loader, device, fp16):
    model.eval()
    labels, values, indices = [], [], []
    for images, batch_labels, batch_indices in loader:
        images = images.to(device, non_blocking=True)
        batch_scores, _ = score_batch(model, scorer, images, fp16)
        labels.append(batch_labels.numpy())
        values.append(batch_scores.cpu().numpy())
        indices.append(batch_indices.numpy())
    dataset = loader.dataset
    labels, values = np.concatenate(labels), np.concatenate(values)
    order = np.argsort(np.concatenate(indices))
    if not np.array_equal(np.concatenate(indices)[order], np.arange(len(dataset))):
        raise RuntimeError("Scoring did not produce one result per sample.")
    if not np.isfinite(values).all():
        raise RuntimeError("Scoring produced a non-finite result.")
    return Scores(labels[order], values[order])


def calibrate(scores, percentile):
    normals = scores.values[scores.labels == 0]
    if normals.size == 0:
        raise ValueError("Threshold calibration requires normal validation samples.")
    return float(np.percentile(normals, percentile))


def summarize(scores, threshold):
    labels, values = scores.labels, scores.values
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Evaluation metrics require both binary labels.")
    precision, recall, _ = precision_recall_curve(labels, values)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    positive = values >= threshold
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "ap": float(average_precision_score(labels, values)),
        "f1_max": float(f1.max()),
        "threshold": threshold,
        "tpr": float(positive[labels == 1].mean()),
        "fpr": float(positive[labels == 0].mean()),
        "tn": int((~positive & (labels == 0)).sum()),
        "fp": int((positive & (labels == 0)).sum()),
        "fn": int((~positive & (labels == 1)).sum()),
        "tp": int((positive & (labels == 1)).sum()),
        "count": len(labels),
    }

