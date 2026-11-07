"""Focused CPU tests for the CIFAR-10 ResNet-18 definition."""

import pytest
import torch
from torch import nn

from models.resnet import CIFARResNet18


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        network = CIFARResNet18()
    return network.eval()


def test_cifar_architecture(model):
    conv = model.backbone.conv1
    assert isinstance(conv, nn.Conv2d)
    assert conv.in_channels == 3
    assert conv.out_channels == 64
    assert conv.kernel_size == (3, 3)
    assert conv.stride == (1, 1)
    assert conv.padding == (1, 1)
    assert conv.bias is None
    assert isinstance(model.backbone.maxpool, nn.Identity)
    assert len(model.backbone.layer1) == 2
    assert len(model.backbone.layer2) == 2
    assert len(model.backbone.layer3) == 2
    assert len(model.backbone.layer4) == 2
    assert isinstance(model.backbone.fc, nn.Linear)
    assert model.backbone.fc.in_features == 512
    assert model.backbone.fc.out_features == 10


def test_forward_shape_and_finite_logits(model):
    images = torch.linspace(0, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (2, 10)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_internal_normalization_and_input_preservation(model):
    images = torch.tensor((0.2, 0.5, 0.8), dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 32, 32).clone()
    original = images.clone()
    seen = []

    def capture_backbone_input(_module, inputs):
        seen.append(inputs[0].detach().clone())

    handle = model.backbone.register_forward_pre_hook(capture_backbone_input)
    try:
        with torch.no_grad():
            model(images)
    finally:
        handle.remove()

    assert "mean" in dict(model.named_buffers())
    assert "std" in dict(model.named_buffers())
    assert len(seen) == 1
    expected_mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
    expected_std = torch.tensor((0.2023, 0.1994, 0.2010)).view(1, 3, 1, 1)
    assert torch.allclose(seen[0], (original - expected_mean) / expected_std)
    assert torch.equal(images, original)


def test_input_gradient_is_finite_and_nonzero(model):
    images = torch.full((1, 3, 32, 32), 0.5, requires_grad=True)
    model(images).sum().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()
    assert torch.count_nonzero(images.grad) > 0
