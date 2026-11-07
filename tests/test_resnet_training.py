"""Focused CPU tests for the ResNet one-epoch training core."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from training.resnet import train_one_epoch


class TrackedDataset(Dataset):
    def __init__(self):
        self.images = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.labels = torch.tensor([0, 1, 0])
        self.read_indices = []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        self.read_indices.append(index)
        return self.images[index], self.labels[index]


def test_training_updates_parameters_and_reads_only_supplied_loader():
    dataset = TrackedDataset()
    model = nn.Linear(2, 2, bias=False).eval()
    with torch.no_grad():
        model.weight.zero_()
    before = model.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    metrics = train_one_epoch(model, DataLoader(dataset, batch_size=2), optimizer, "cpu")

    assert model.training
    assert not torch.equal(model.weight, before)
    assert dataset.read_indices == [0, 1, 2]
    assert metrics.num_samples == 3


class ModeRecordingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2))
        self.seen_training_modes = []

    def forward(self, logits):
        self.seen_training_modes.append(self.training)
        return logits + self.bias


def test_sample_weighted_metrics_across_uneven_batches():
    logits = torch.tensor([
        [3.0, 0.0], [0.0, 2.0], [2.0, 0.0], [4.0, 1.0], [0.0, 3.0],
    ])
    labels = torch.tensor([0, 1, 1, 0, 0])
    model = ModeRecordingClassifier().eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

    metrics = train_one_epoch(model, loader, optimizer, torch.device("cpu"))

    assert model.seen_training_modes == [True, True, True]
    assert model.training
    assert metrics.num_samples == 5
    assert metrics.loss == pytest.approx(nn.functional.cross_entropy(logits, labels).item())
    assert metrics.accuracy == pytest.approx(3 / 5)


def test_empty_loader_is_rejected():
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    empty = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))

    with pytest.raises(ValueError, match="empty loader"):
        train_one_epoch(model, empty, optimizer, "cpu")
