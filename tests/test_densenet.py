"""Tests for the DenseNet-121 CIFAR-10 wrapper (requires network access)."""

import pytest
import torch

from models.densenet import DenseNet121CIFAR10


@pytest.fixture(scope="module")
def model():
    try:
        return DenseNet121CIFAR10(pretrained=True).freeze()
    except Exception as exc:  # pragma: no cover - network-dependent
        pytest.skip(f"DenseNet-121 CIFAR-10 weights unavailable: {exc}")


@pytest.mark.integration
def test_densenet_is_frozen_and_in_eval_mode(model):
    assert all(not p.requires_grad for p in model.parameters())
    assert not model.training


@pytest.mark.integration
def test_densenet_forward_shape(model):
    logits = model(torch.rand(4, 3, 32, 32))
    assert logits.shape == (4, 10)


@pytest.mark.integration
def test_densenet_rejects_wrong_channel_count(model):
    with pytest.raises(ValueError):
        model(torch.rand(2, 1, 32, 32))
