from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.datasets import MNIST


@lru_cache(maxsize=4)
def load_mnist(root, train):
    return MNIST(str(root), train=train)


def prepare_mnist(root, download_if_missing=False):
    root = Path(root).expanduser().resolve()
    try:
        load_mnist(root, True)
    except RuntimeError:
        if not download_if_missing:
            raise
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(root / ".download.lock"), timeout=600):
            MNIST(str(root), train=True, download=True)
    return root


@lru_cache(maxsize=4)
def training_splits(root):
    digits = load_mnist(root, True).targets.numpy()
    rng = np.random.default_rng(1)
    per_digit = [rng.permutation(np.flatnonzero(digits == digit)) for digit in range(10)]
    validation = np.concatenate([indices[:300] for indices in per_digit])
    remaining_normals = np.concatenate([indices[300:] for indices in per_digit[:5]])
    train, calibration = train_test_split(
        remaining_normals, train_size=27_500, random_state=1, stratify=digits[remaining_normals],
    )
    if (len(digits), len(validation), len(calibration)) != (60_000, 3_000, 1_596):
        raise ValueError("Unexpected MNIST training data or split sizes.")
    return {"train": sorted(train.tolist()), "validation": sorted(validation.tolist()),
            "calibration": sorted(calibration.tolist())}


def mnist_training_fingerprint(root):
    indices = training_splits(Path(root))["train"]
    return sha256("\n".join(map(str, indices)).encode("ascii")).hexdigest()


class MnistDigits(Dataset):
    def __init__(self, root, split, transform):
        root = Path(root)
        test = split == "test"
        self.dataset = load_mnist(root, not test)
        self.indices = list(range(len(self.dataset))) if test else training_splits(root)[split]
        self.transform = transform
        self.groups = self.dataset.targets[self.indices].tolist()
        self.labels = [int(digit >= 5) for digit in self.groups]
        prefix = "test" if test else "train"
        self.ids = [f"{prefix}/{index:05d}" for index in self.indices]
        if test and (self.labels.count(0), self.labels.count(1)) != (5_139, 4_861):
            raise ValueError("Unexpected MNIST test class counts.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, _ = self.dataset[self.indices[index]]
        return self.transform(image), self.labels[index], index
