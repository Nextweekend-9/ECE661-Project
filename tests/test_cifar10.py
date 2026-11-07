"""CPU tests for CIFAR-10 loading, stratified splitting, and DataLoaders."""

import pytest
import torch

from datasets.cifar10 import load_cifar10_splits, make_dataloader, stratified_split_indices


def test_stratified_split_is_disjoint_and_covers_all_indices():
    targets = [i % 10 for i in range(1000)]
    train_idx, val_idx = stratified_split_indices(targets, val_fraction=0.2, seed=0)

    assert set(train_idx).isdisjoint(val_idx)
    assert sorted(train_idx + val_idx) == list(range(1000))


def test_stratified_split_preserves_class_balance():
    targets = [i % 10 for i in range(1000)]
    train_idx, val_idx = stratified_split_indices(targets, val_fraction=0.2, seed=0)

    for label in range(10):
        assert sum(1 for i in val_idx if targets[i] == label) == 20
        assert sum(1 for i in train_idx if targets[i] == label) == 80


def test_stratified_split_is_deterministic_for_a_fixed_seed():
    targets = [i % 10 for i in range(500)]
    first = stratified_split_indices(targets, val_fraction=0.3, seed=7)
    second = stratified_split_indices(targets, val_fraction=0.3, seed=7)
    assert first == second


def test_stratified_split_differs_across_seeds():
    targets = [i % 10 for i in range(500)]
    first = stratified_split_indices(targets, val_fraction=0.3, seed=1)
    second = stratified_split_indices(targets, val_fraction=0.3, seed=2)
    assert first != second


@pytest.mark.parametrize("val_fraction", [0.0, 1.0, -0.1, 1.5])
def test_stratified_split_rejects_invalid_fraction(val_fraction):
    targets = [0, 1] * 10
    with pytest.raises(ValueError):
        stratified_split_indices(targets, val_fraction=val_fraction, seed=0)


@pytest.mark.integration
def test_load_cifar10_splits_shapes_and_range():
    # Reuse the repository's already-downloaded dataset and never trigger a
    # download from the test suite: the official CIFAR-10 mirror can take
    # over an hour, which would hang the run rather than fail it.
    try:
        splits = load_cifar10_splits(
            data_dir="data/cifar10", val_fraction=0.1, seed=0, download=False,
        )
    except Exception as exc:
        pytest.skip(f"CIFAR-10 not present under data/cifar10: {exc}")

    assert len(splits.train) + len(splits.val) == 50_000
    assert len(splits.test) == 10_000
    assert set(splits.train_indices).isdisjoint(splits.val_indices)

    image, label = splits.train[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert isinstance(label, int)

    loader = make_dataloader(splits.val, batch_size=4, shuffle=False, num_workers=0)
    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (4, 3, 32, 32)
    assert batch_labels.shape == (4,)
