"""Targeted patch gradient, projection, classifier integrity and ASR tests."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.targeted import (freeze_classifier, optimize_targeted_patch, patch_statistics,
                             targeted_loss, validate_attack_settings)
from evaluation.targeted import evaluate_targeted, targeted_asr
from models import CIFAR10Normalize
from scripts.pilot_targeted_patch import model_state_snapshot, state_fingerprint


class TinyClassifier(nn.Module):
    """A differentiable normalized classifier with BatchNorm/dropout to freeze."""

    def __init__(self):
        super().__init__()
        self.preprocess = CIFAR10Normalize()
        self.features = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout2d(0.5),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(3, 2)
        with torch.no_grad():
            self.head.weight[0].fill_(1)
            self.head.weight[1].fill_(-1)
            self.head.bias.zero_()

    def forward(self, images):
        return self.head(self.features(self.preprocess(images)))


def training_loader():
    return DataLoader(TensorDataset(torch.full((4, 3, 32, 32), 0.5), torch.ones(4, dtype=torch.long)),
                       batch_size=2, shuffle=False)


def test_patch_gradient_and_loss_improvement_with_frozen_normalized_classifier():
    model = freeze_classifier(TinyClassifier())
    before = model_state_snapshot(model)
    patch = nn.Parameter(torch.full((3, 7, 7), 0.2))
    original_patch = patch.detach().clone()
    initial_loss = targeted_loss(model, training_loader(), patch, target_class=0,
                                 location=(25, 25), device="cpu")
    history = optimize_targeted_patch(model, training_loader(), patch, target_class=0,
                                      location=(25, 25), steps=4, learning_rate=0.05,
                                      device="cpu", log_every=0)
    final_loss = targeted_loss(model, training_loader(), patch, target_class=0,
                               location=(25, 25), device="cpu")
    assert final_loss < initial_loss and not torch.equal(original_patch, patch)
    assert len(history) == 4 and history[-1]["samples_seen"] == 8
    assert all(row["gradient_l2"] > 0 for row in history)
    assert all(torch.isfinite(torch.tensor(row["targeted_loss"])) for row in history)
    assert all(row["learning_rate"] == 0.05 for row in history)
    assert patch.grad is not None and torch.isfinite(patch.grad).all()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not module.training for module in model.modules())
    after = model_state_snapshot(model)
    assert state_fingerprint(before) == state_fingerprint(after)
    for name in before:
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)


def test_projection_after_each_update_even_with_large_adam_steps():
    model = freeze_classifier(TinyClassifier())
    patch = nn.Parameter(torch.full((3, 7, 7), 0.5))
    history = optimize_targeted_patch(model, training_loader(), patch, target_class=0,
                                      location=(0, 0), steps=2, learning_rate=20,
                                      device="cpu", log_every=0)
    assert all(0 <= row["patch_min"] <= row["patch_max"] <= 1 for row in history)
    assert patch_statistics(patch)["boundary_fraction"] == 1


def test_optimizer_refuses_unfrozen_classifier():
    patch = nn.Parameter(torch.full((3, 7, 7), 0.5))
    model = TinyClassifier().eval()
    with pytest.raises(ValueError, match="frozen"):
        optimize_targeted_patch(model, training_loader(), patch, target_class=0,
                                location=(0, 0), steps=1, learning_rate=0.05, device="cpu")
    model = freeze_classifier(model)
    model.features[0].train()
    with pytest.raises(ValueError, match="evaluation"):
        optimize_targeted_patch(model, training_loader(), patch, target_class=0,
                                location=(0, 0), steps=1, learning_rate=0.05, device="cpu")


def test_targeted_asr_excludes_clean_errors_and_true_target_labels():
    labels = torch.tensor([0, 1, 2, 3, 4])
    clean = torch.tensor([0, 1, 2, 4, 4])
    learned = torch.tensor([0, 0, 2, 0, 0])
    result = targeted_asr(clean, learned, labels, target_class=0)
    assert result.numerator == 2 and result.denominator == 3
    assert result.asr == pytest.approx(2 / 3)


def test_targeted_asr_empty_eligible_set_is_explicit():
    result = targeted_asr(torch.tensor([0, 2]), torch.tensor([0, 0]), torch.tensor([0, 1]), target_class=0)
    assert result.numerator == result.denominator == 0 and result.asr is None


def test_targeted_asr_shape_validation():
    with pytest.raises(ValueError, match="one-dimensional"):
        targeted_asr(torch.tensor([1]), torch.tensor([0, 0]), torch.tensor([1]), target_class=0)


def test_evaluation_control_and_learned_patch_use_identical_eligibility():
    class PixelClassifier(nn.Module):
        def forward(self, images):
            pixel = images[:, 0, 0, 0]
            return 5 * torch.stack((1 - pixel, pixel), dim=1)
    model = freeze_classifier(PixelClassifier())
    images = torch.zeros(3, 3, 32, 32)
    images[1:, 0, 0, 0] = 1
    loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 0])), batch_size=2)
    evaluation, records = evaluate_targeted(model, loader, torch.zeros(3, 1, 1), torch.ones(3, 1, 1),
                                           target_class=0, location=(0, 0), device="cpu")
    assert evaluation["clean_correct"] == 2 and evaluation["total_samples"] == 3
    assert evaluation["learned"].numerator == 1 and evaluation["learned"].denominator == 1
    assert evaluation["random"].numerator == 0 and evaluation["random"].denominator == 1
    assert [row["eligible"] for row in records] == [False, True, False]
    assert [row["sample_index"] for row in records] == [0, 1, 2]
    assert records[1]["patched_target_probability"] > records[1]["random_target_probability"]


@pytest.mark.parametrize("location", [(-1, 0), (0, -1), (26, 25), (25, 26)])
def test_out_of_bounds_locations_rejected(location):
    with pytest.raises(ValueError, match="within"):
        validate_attack_settings(7, location, 0)


def test_invalid_initial_patch_rejected():
    model = freeze_classifier(TinyClassifier())
    patch = nn.Parameter(torch.full((3, 7, 7), 1.1))
    with pytest.raises(ValueError, match="Initial patch"):
        optimize_targeted_patch(model, training_loader(), patch, target_class=0,
                                location=(0, 0), steps=1, learning_rate=0.05, device="cpu")


def test_probe_refuses_true_target_samples():
    model = freeze_classifier(TinyClassifier())
    loader = DataLoader(TensorDataset(torch.zeros(1, 3, 32, 32), torch.zeros(1, dtype=torch.long)))
    with pytest.raises(ValueError, match="exclude"):
        targeted_loss(model, loader, torch.ones(3, 7, 7), target_class=0, location=(0, 0), device="cpu")


def test_empty_attack_loader_rejected():
    model = freeze_classifier(TinyClassifier())
    loader = DataLoader(TensorDataset(torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        optimize_targeted_patch(model, loader, nn.Parameter(torch.ones(3, 7, 7)), target_class=0,
                                location=(0, 0), steps=1, learning_rate=0.05, device="cpu")


def test_checkpoint_callback_preserves_continuous_trajectory_and_adam_state():
    snapshots = {}

    def callback(row, patch, optimizer):
        if row["step"] in (2, 4):
            optimizer_step = int(next(iter(optimizer.state.values()))["step"])
            snapshots[row["step"]] = (patch.clone(), optimizer_step)
        # The callback receives a copy, so accidental edits cannot alter training.
        patch.fill_(0)
        row["targeted_loss"] = -1

    model = freeze_classifier(TinyClassifier())
    initial = torch.full((3, 7, 7), 0.2)
    plain = nn.Parameter(initial.clone())
    observed = nn.Parameter(initial.clone())
    kwargs = dict(target_class=0, location=(25, 25), steps=4,
                  learning_rate=0.05, device="cpu", log_every=0)
    plain_history = optimize_targeted_patch(model, training_loader(), plain, **kwargs)
    observed_history = optimize_targeted_patch(model, training_loader(), observed,
                                              on_step=callback, **kwargs)
    torch.testing.assert_close(plain, observed, rtol=0, atol=0)
    assert plain_history == observed_history
    assert snapshots[2][1] == 2 and snapshots[4][1] == 4
    torch.testing.assert_close(snapshots[4][0], observed, rtol=0, atol=0)
    assert not torch.equal(snapshots[2][0], snapshots[4][0])
