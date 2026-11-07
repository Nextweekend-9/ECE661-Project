"""Small CPU checks for CIFAR VGG and the future patch gradient path."""

import pytest
import torch
from torch import nn

from attacks.patch import apply_patch
from models import CIFAR10Normalize, VGG16BN


def test_preprocessing_values_gradients_and_input_preservation():
    normalize = CIFAR10Normalize().double()
    images = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float64, requires_grad=True)
    original = images.detach().clone()
    result = normalize(images)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float64).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float64).view(1, 3, 1, 1)
    torch.testing.assert_close(result, (images - mean) / std)
    result.sum().backward()
    torch.testing.assert_close(images.grad, (1 / std).expand_as(images))
    torch.testing.assert_close(images.detach(), original)
    assert not list(normalize.parameters())
    assert set(normalize.state_dict()) == {"mean", "std"}


@pytest.fixture(scope="module")
def model():
    # Keep random initialization reproducible without changing other tests' RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(661)
        return VGG16BN().eval()


def test_architecture_and_batch_logits(model):
    assert sum(isinstance(m, nn.Conv2d) for m in model.modules()) == 13
    assert sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()) == 13
    assert sum(isinstance(m, nn.MaxPool2d) for m in model.modules()) == 5
    assert sum(isinstance(m, nn.Linear) for m in model.modules()) == 3
    with torch.no_grad():
        logits = model(torch.full((2, 3, 32, 32), 0.5))
    assert logits.shape == (2, 10) and torch.isfinite(logits).all()
    assert not any(isinstance(m, nn.Softmax) for m in model.modules())


@pytest.mark.parametrize("images,error", [
    (torch.zeros(1, 3, 224, 224), ValueError),
    (torch.zeros(3, 32, 32), ValueError),
    (torch.zeros(0, 3, 32, 32), ValueError),
    (torch.zeros(1, 3, 32, 32, dtype=torch.uint8), TypeError),
])
def test_input_contract(model, images, error):
    with pytest.raises(error):
        model(images)


def test_frozen_classifier_backpropagates_to_shared_patch(model):
    model.requires_grad_(False)
    try:
        images = torch.full((1, 3, 32, 32), 0.5)
        patch = torch.full((3, 5, 5), 0.7, requires_grad=True)
        patched = apply_patch(images, patch, locations=torch.tensor([[12, 12]]))
        loss = nn.functional.cross_entropy(model(patched), torch.tensor([1]))
        loss.backward()
        assert torch.isfinite(loss)
        assert patch.grad is not None and torch.isfinite(patch.grad).all()
        assert patch.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.parameters())
    finally:
        model.requires_grad_(True)
