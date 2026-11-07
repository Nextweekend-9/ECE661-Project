"""One-epoch classifier training for the CIFAR-10 ResNet baseline."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation.clean import ClassificationMetrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
) -> ClassificationMetrics:
    """Train on labeled batches and return sample-weighted loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = len(labels)
        total_loss += loss.item() * batch_size
        correct += (logits.detach().argmax(1) == labels).sum().item()
        count += batch_size

    if count == 0:
        raise ValueError("Cannot train on an empty loader")
    return ClassificationMetrics(total_loss / count, correct / count, count)
