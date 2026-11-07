"""CPU tests for shared augmentation and clean evaluation utilities."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from datasets.augmentation import AugmentedDataset
from evaluation.clean import evaluate_clean


def test_augmentation_preserves_labels_pixels_and_source_data():
    images = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    images = images / images.max()
    labels = torch.tensor([3, 7])
    original = images.clone()
    dataset = AugmentedDataset(TensorDataset(images, labels))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        first, first_label = dataset[0]
        torch.manual_seed(42)
        repeated, repeated_label = dataset[0]

    assert len(dataset) == 2
    assert first.shape == (3, 32, 32)
    assert first.dtype == torch.float32
    assert torch.all((first >= 0) & (first <= 1))
    assert first_label.item() == repeated_label.item() == 3
    assert torch.equal(first, repeated)
    assert not torch.equal(first, original[0])
    assert torch.equal(images, original)
    assert labels.tolist() == [3, 7]


class RecordingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.modes = []
        self.grad_modes = []

    def forward(self, logits):
        self.modes.append(self.training)
        self.grad_modes.append(torch.is_grad_enabled())
        return logits


@pytest.mark.parametrize("initially_training", [True, False])
def test_clean_metrics_and_model_mode_with_uneven_batches(initially_training):
    logits = torch.tensor([
        [3.0, 0.0], [0.0, 2.0], [2.0, 0.0], [4.0, 1.0], [0.0, 3.0],
    ])
    labels = torch.tensor([0, 1, 1, 0, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    model = RecordingClassifier().train(initially_training)

    metrics = evaluate_clean(model, loader, "cpu")

    expected_loss = nn.functional.cross_entropy(logits, labels).item()
    expected_accuracy = (logits.argmax(1) == labels).float().mean().item()
    assert metrics.num_samples == 5
    assert metrics.loss == pytest.approx(expected_loss)
    assert metrics.accuracy == pytest.approx(expected_accuracy)
    assert model.modes == [False, False, False]
    assert model.grad_modes == [False, False, False]
    assert model.training is initially_training
