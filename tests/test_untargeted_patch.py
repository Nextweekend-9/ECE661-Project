"""CPU tests for one untargeted universal patch optimization step."""

import pytest
import torch
from torch import nn

from attacks.untargeted import optimize_untargeted_step


class TinyClassifier(nn.Module):
    def __init__(self, with_batch_norm=False):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.normalizer = nn.BatchNorm2d(3) if with_batch_norm else nn.Identity()
        self.seen_images = []
        self.seen_modes = []

    def forward(self, images):
        self.seen_images.append(images.detach().clone())
        self.seen_modes.append(self.training)
        mean = self.normalizer(images).mean(dim=(1, 2, 3))
        return torch.stack((self.scale * mean, -self.scale * mean), dim=1)


def inputs(batch_size=2, value=0.5):
    images = torch.zeros(batch_size, 3, 4, 4)
    labels = torch.zeros(batch_size, dtype=torch.long)
    patch = nn.Parameter(torch.full((3, 2, 2), value))
    locations = torch.zeros(batch_size, 2, dtype=torch.long)
    return images, labels, patch, locations


def step(model, patch, images, labels, locations, learning_rate=0.1):
    optimizer = torch.optim.SGD([patch], lr=learning_rate)
    return optimize_untargeted_step(
        model, patch, images, labels, locations=locations, optimizer=optimizer,
    )


def test_step_changes_patch_and_increases_true_label_cross_entropy():
    model = TinyClassifier()
    images, labels, patch, locations = inputs()
    original = patch.detach().clone()

    metrics = step(model, patch, images, labels, locations, learning_rate=0.5)
    with torch.no_grad():
        patched_after = images.clone()
        patched_after[:, :, :2, :2] = patch
        loss_after = nn.functional.cross_entropy(model(patched_after), labels)

    assert not torch.equal(patch, original)
    assert loss_after.item() > metrics["loss"]
    assert patch.grad is not None and torch.isfinite(patch.grad).all()
    assert patch.shape == (3, 2, 2)


def test_classifier_is_evaluated_frozen_and_restored_without_gradients():
    model = TinyClassifier(with_batch_norm=True)
    model.train()
    images, labels, patch, locations = inputs()
    scale_before = model.scale.detach().clone()
    running_mean_before = model.normalizer.running_mean.clone()

    step(model, patch, images, labels, locations)

    torch.testing.assert_close(model.scale, scale_before)
    torch.testing.assert_close(model.normalizer.running_mean, running_mean_before)
    assert model.scale.grad is None
    assert model.training and model.normalizer.training
    assert model.seen_modes == [False]
    assert model.scale.requires_grad


def test_one_patch_is_shared_and_only_selected_regions_are_replaced():
    model = TinyClassifier()
    images = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4) / 100
    labels = torch.tensor([0, 1])
    patch = nn.Parameter(torch.full((3, 2, 2), 0.7))
    locations = torch.tensor([[0, 1], [2, 2]])
    original_images = images.clone()
    original_patch = patch.detach().clone()
    original_locations = locations.clone()

    metrics = step(model, patch, images, labels, locations)

    expected = original_images.clone()
    expected[0, :, 0:2, 1:3] = original_patch
    expected[1, :, 2:4, 2:4] = original_patch
    torch.testing.assert_close(model.seen_images[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(images, original_images, rtol=0, atol=0)
    torch.testing.assert_close(locations, original_locations, rtol=0, atol=0)
    assert model.seen_images[0].shape == (2, 3, 4, 4)
    assert metrics["num_samples"] == 2
    assert 0 <= metrics["accuracy"] <= 1


@pytest.mark.parametrize("label,value,expected", [(0, 0.1, 0.0), (1, 0.9, 1.0)])
def test_patch_is_projected_into_pixel_range(label, value, expected):
    model = TinyClassifier()
    images, labels, patch, locations = inputs(batch_size=1, value=value)
    labels.fill_(label)

    step(model, patch, images, labels, locations, learning_rate=100.0)

    assert torch.all((0 <= patch) & (patch <= 1))
    torch.testing.assert_close(patch, torch.full_like(patch, expected))


def test_repeated_steps_keep_patch_gradient_connected():
    model = TinyClassifier()
    images, labels, patch, locations = inputs()
    optimizer = torch.optim.SGD([patch], lr=0.05)
    losses = []

    for _ in range(3):
        metrics = optimize_untargeted_step(
            model, patch, images, labels, locations=locations, optimizer=optimizer,
        )
        losses.append(metrics["loss"])
        assert patch.grad is not None and torch.isfinite(patch.grad).all()

    assert losses[0] < losses[1] < losses[2]
    assert model.scale.grad is None


def test_optimizer_rejects_non_patch_parameters_without_updates():
    model = TinyClassifier()
    images, labels, patch, locations = inputs()
    optimizer = torch.optim.SGD([patch, model.scale], lr=0.1)
    original_patch = patch.detach().clone()
    original_scale = model.scale.detach().clone()

    with pytest.raises(ValueError, match="only the shared patch"):
        optimize_untargeted_step(
            model, patch, images, labels, locations=locations, optimizer=optimizer,
        )

    torch.testing.assert_close(patch, original_patch)
    torch.testing.assert_close(model.scale, original_scale)


def test_labels_must_match_batch_and_use_integer_class_indices():
    model = TinyClassifier()
    images, labels, patch, locations = inputs()
    optimizer = torch.optim.SGD([patch], lr=0.1)

    with pytest.raises(ValueError, match="shape"):
        optimize_untargeted_step(
            model, patch, images, labels[:1], locations=locations, optimizer=optimizer,
        )
    with pytest.raises(TypeError, match="integer"):
        optimize_untargeted_step(
            model, patch, images, labels.float(), locations=locations, optimizer=optimizer,
        )
