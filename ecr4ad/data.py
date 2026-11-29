from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .bmad import BmadTiles, prepare_bmad
from .mnist import MnistDigits, prepare_mnist


@dataclass(frozen=True)
class DatasetSource:
    prepare: Callable
    dataset: type
    calibration_split: str | None = None


DATASETS = {
    "bmad": DatasetSource(prepare_bmad, BmadTiles),
    "mnist": DatasetSource(prepare_mnist, MnistDigits, calibration_split="calibration"),
}


def dataset_source(config):
    try:
        source = DATASETS[config.name]
    except KeyError as error:
        raise ValueError(f"Unknown dataset: {config.name}") from error
    return source.prepare(config.root, config.download_if_missing), source


def make_loader(dataset, training, data, device, shuffle=False, seed=0):
    return DataLoader(
        dataset,
        batch_size=training.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        num_workers=data.workers,
        pin_memory=device.type == "cuda",
    )


def describe(dataset):
    return list(zip(dataset.ids, dataset.labels))
