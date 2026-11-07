"""Focused tests for untargeted patch evaluation."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation.untargeted import evaluate_untargeted


class PixelClassifier(nn.Module):
    def __init__(self, location=(0, 0)):
        super().__init__()
        self.normalizer = nn.BatchNorm2d(3)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.location = location
        self.seen_images = []
        self.seen_modes = []
        self.seen_grad_modes = []

    def forward(self, images):
        self.seen_images.append(images.detach().clone())
        self.seen_modes.append(self.training)
        self.seen_grad_modes.append(torch.is_grad_enabled())
        values = self.normalizer(images)[:, 0, *self.location]
        return self.scale * torch.stack((0.5 - values, values - 0.5), dim=1)


def make_loader(values, labels, *, batch_size=2, image_size=2, location=(0, 0)):
    images = torch.zeros(len(values), 3, image_size, image_size)
    images[:, 0, *location] = torch.tensor(values, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size), images


def test_known_counts_shared_denominator_and_uneven_batches():
    loader, images = make_loader([0, 1, 1, 1, 0], [0, 1, 0, 1, 1])
    model = PixelClassifier()
    model.train()
    running_mean = model.normalizer.running_mean.clone()
    learned = torch.ones(3, 1, 1)
    random = torch.zeros(3, 1, 1)

    result = evaluate_untargeted(
        model, loader, learned, random, location=(0, 0), device="cpu"
    )

    assert result == {
        "total_samples": 5,
        "clean_correct": 3,
        "learned_successes": 1,
        "random_successes": 2,
        "learned_asr": pytest.approx(1 / 3),
        "random_asr": pytest.approx(2 / 3),
        "clean_accuracy": pytest.approx(3 / 5),
        "learned_accuracy": pytest.approx(3 / 5),
        "random_accuracy": pytest.approx(2 / 5),
    }
    assert len(model.seen_images) == 9  # One clean and two patched calls per batch.
    for batch_index, batch_start in enumerate((0, 2, 4)):
        clean_images = model.seen_images[batch_index * 3]
        torch.testing.assert_close(clean_images, images[batch_start : batch_start + len(clean_images)])
    assert model.seen_modes == [False] * 9
    assert model.seen_grad_modes == [False] * 9
    assert model.training
    torch.testing.assert_close(model.normalizer.running_mean, running_mean)
    assert model.scale.grad is None


def test_both_patches_use_the_same_fixed_location_without_mutating_inputs():
    loader, images = make_loader(
        [0, 1], [0, 1], image_size=3, location=(1, 1)
    )
    original_images = images.clone()
    learned = torch.ones(3, 1, 1)
    random = torch.zeros(3, 1, 1)
    original_learned = learned.clone()
    original_random = random.clone()
    model = PixelClassifier(location=(1, 1))

    evaluate_untargeted(
        model, loader, learned, random, location=(1, 1), device="cpu"
    )

    expected_learned = images.clone()
    expected_learned[:, :, 1, 1] = 1
    expected_random = images.clone()
    expected_random[:, :, 1, 1] = 0
    torch.testing.assert_close(model.seen_images[1], expected_learned)
    torch.testing.assert_close(model.seen_images[2], expected_random)
    torch.testing.assert_close(images, original_images)
    torch.testing.assert_close(learned, original_learned)
    torch.testing.assert_close(random, original_random)


@pytest.mark.parametrize("initial_training", [False, True])
def test_zero_clean_correct_has_undefined_asr_and_restores_mode(initial_training):
    loader, _ = make_loader([1, 1], [0, 0])
    model = PixelClassifier()
    model.train(initial_training)

    result = evaluate_untargeted(
        model,
        loader,
        torch.ones(3, 1, 1),
        torch.zeros(3, 1, 1),
        location=(0, 0),
        device="cpu",
    )

    assert result["total_samples"] == 2
    assert result["clean_correct"] == 0
    assert result["learned_successes"] == 0
    assert result["random_successes"] == 0
    assert result["learned_asr"] is None
    assert result["random_asr"] is None
    assert result["clean_accuracy"] == 0
    assert result["learned_accuracy"] == 0
    assert result["random_accuracy"] == 1
    assert model.training is initial_training


@pytest.mark.parametrize(
    "invalid_patch",
    [
        torch.full((3, 1, 1), -0.1),
        torch.full((3, 1, 1), 1.1),
        torch.full((3, 1, 1), float("nan")),
        torch.full((3, 1, 1), float("inf")),
    ],
)
def test_rejects_invalid_patch_pixels(invalid_patch):
    loader, _ = make_loader([0], [0])
    with pytest.raises(ValueError, match="patch pixels"):
        evaluate_untargeted(
            PixelClassifier(),
            loader,
            invalid_patch,
            torch.zeros(3, 1, 1),
            location=(0, 0),
            device="cpu",
        )


def test_rejects_unmatched_patch_shapes():
    loader, _ = make_loader([0], [0])
    with pytest.raises(ValueError, match="identical"):
        evaluate_untargeted(
            PixelClassifier(),
            loader,
            torch.zeros(3, 1, 1),
            torch.zeros(3, 2, 2),
            location=(0, 0),
            device="cpu",
        )


def test_restores_mode_when_placement_fails():
    loader, _ = make_loader([0], [0])
    model = PixelClassifier()
    model.train()
    with pytest.raises(ValueError, match="entirely within the image"):
        evaluate_untargeted(
            model,
            loader,
            torch.zeros(3, 1, 1),
            torch.zeros(3, 1, 1),
            location=(2, 2),
            device="cpu",
        )
    assert model.training


def test_empty_loader_is_rejected_without_changing_model_mode():
    loader = DataLoader(
        TensorDataset(torch.empty(0, 3, 2, 2), torch.empty(0, dtype=torch.long)),
        batch_size=2,
    )
    model = PixelClassifier()
    model.train()
    with pytest.raises(ValueError, match="empty loader"):
        evaluate_untargeted(
            model,
            loader,
            torch.zeros(3, 1, 1),
            torch.zeros(3, 1, 1),
            location=(0, 0),
            device="cpu",
        )
    assert model.training
