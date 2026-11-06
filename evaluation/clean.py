"""Clean labeled evaluation, independent of training and adversarial attacks."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ClassificationMetrics:
    """Sample-weighted mean cross-entropy and accuracy in [0, 1]."""

    loss: float
    accuracy: float
    num_samples: int


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader, device: torch.device | str) -> ClassificationMetrics:
    """Evaluate raw pixel inputs with no parameter/BatchNorm updates.

    The caller supplies a labeled loader with no random augmentation. Model
    training mode is restored on exit. Normalization remains inside the model.
    """
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            total_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
        if count == 0:
            raise ValueError("Cannot evaluate an empty loader")
        return ClassificationMetrics(total_loss / count, correct / count, count)
    finally:
        model.train(was_training)
