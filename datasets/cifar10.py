"""Shared CIFAR-10 loading, stratified train/val splitting, and DataLoaders.

Images are returned as float32 tensors in [0, 1] with shape [3, 32, 32].
This module does not normalize images. Normalization is model-specific and
must happen inside each model wrapper (see models/), after any patch has
been applied, so that attacks.patch.apply_patch always operates on raw
[0, 1] pixels as required by its contract.

The official CIFAR-10 test split (10,000 images) is never touched here
beyond loading it unmodified; it is reserved for final evaluation per the
project proposal. The validation set is a stratified subset carved out of
the official 50,000-image training split, selected with a fixed seed so
all team members can reproduce the same split.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

NUM_CLASSES = 10
CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

EVAL_TRANSFORM = transforms.ToTensor()
TRAIN_AUGMENT_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])


@dataclass
class CIFAR10Splits:
    train: Dataset
    val: Dataset
    test: Dataset
    train_indices: list
    val_indices: list


def stratified_split_indices(
    targets: Sequence[int], val_fraction: float, seed: int,
) -> tuple[list, list]:
    """Split indices into (train, val), preserving per-class proportions.

    Each class contributes round(count * val_fraction) examples to the
    validation set; the rest go to train. The split is deterministic for a
    given (targets, val_fraction, seed) triple.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")

    by_class: dict = {}
    for index, label in enumerate(targets):
        by_class.setdefault(int(label), []).append(index)

    rng = random.Random(seed)
    train_indices: list = []
    val_indices: list = []
    for label in sorted(by_class):
        indices = by_class[label][:]
        rng.shuffle(indices)
        num_val = round(len(indices) * val_fraction)
        val_indices.extend(indices[:num_val])
        train_indices.extend(indices[num_val:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def load_cifar10_splits(
    data_dir: str = "data/cifar10",
    val_fraction: float = 0.1,
    seed: int = 42,
    augment_train: bool = False,
    download: bool = True,
) -> CIFAR10Splits:
    """Load CIFAR-10 and carve a stratified validation set out of train.

    Args:
        data_dir: Root directory for the (gitignored) downloaded dataset.
        val_fraction: Fraction of the 50,000-image training split reserved
            for validation.
        seed: Seed controlling which indices land in train vs. val.
        augment_train: If True, the train split uses random crop + flip
            augmentation; val and test are always unaugmented. Patch
            optimization and evaluation should use augment_train=False for
            deterministic, reproducible images.
        download: Whether to download CIFAR-10 if not already present
            under data_dir.
    """
    root = str(Path(data_dir))
    train_transform = TRAIN_AUGMENT_TRANSFORM if augment_train else EVAL_TRANSFORM

    train_source = CIFAR10(root=root, train=True, download=download, transform=train_transform)
    val_source = CIFAR10(root=root, train=True, download=download, transform=EVAL_TRANSFORM)
    test = CIFAR10(root=root, train=False, download=download, transform=EVAL_TRANSFORM)

    train_indices, val_indices = stratified_split_indices(train_source.targets, val_fraction, seed)

    train = Subset(train_source, train_indices)
    val = Subset(val_source, val_indices)

    return CIFAR10Splits(
        train=train, val=val, test=test,
        train_indices=train_indices, val_indices=val_indices,
    )


def make_dataloader(
    dataset: Dataset, batch_size: int = 128, shuffle: bool = False, num_workers: int = 2,
) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
    )
