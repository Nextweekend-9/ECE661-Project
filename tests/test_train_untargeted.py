"""CPU tests for the universal untargeted patch training loop."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.train_untargeted import train_untargeted_patch


class RecordingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.seen_images = []
        self.seen_modes = []

    def forward(self, images):
        self.seen_images.append(images.detach().clone())
        self.seen_modes.append(self.training)
        values = images.mean(dim=(1, 2, 3))
        return torch.stack((self.scale * values, -self.scale * values), dim=1)


def make_loader(count=3, batch_size=2):
    images = torch.arange(count, dtype=torch.float32).view(count, 1, 1, 1)
    images = images.expand(count, 3, 4, 4).clone() / max(count, 1)
    labels = torch.zeros(count, dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size), images


def test_initialization_is_reproducible_and_random_control_is_unchanged():
    loader, _ = make_loader()
    first = train_untargeted_patch(
        RecordingClassifier(), loader, patch_size=2, device="cpu", steps=3, seed=17
    )
    second = train_untargeted_patch(
        RecordingClassifier(), loader, patch_size=2, device="cpu", steps=3, seed=17
    )
    expected = torch.rand(3, 2, 2, generator=torch.Generator().manual_seed(17))

    torch.testing.assert_close(first.random_patch, expected, rtol=0, atol=0)
    torch.testing.assert_close(second.random_patch, expected, rtol=0, atol=0)
    torch.testing.assert_close(first.learned_patch, second.learned_patch, rtol=0, atol=0)
    assert not torch.equal(first.learned_patch, first.random_patch)
    assert first.random_patch.data_ptr() != first.learned_patch.data_ptr()


def test_exact_step_count_loader_cycling_and_history(monkeypatch, capsys):
    loader, images = make_loader(count=3, batch_size=2)
    model = RecordingClassifier()
    step_count = 0
    original_step = torch.optim.Adam.step

    def counted_step(optimizer, *args, **kwargs):
        nonlocal step_count
        step_count += 1
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted_step)
    result = train_untargeted_patch(
        model, loader, patch_size=1, device="cpu", steps=5, log_every=2
    )

    assert step_count == 5
    assert len(model.seen_images) == 5
    assert [len(batch) for batch in model.seen_images] == [2, 1, 2, 1, 2]
    for actual, expected_indices in zip(model.seen_images, ((0, 1), (2,), (0, 1), (2,), (0, 1))):
        torch.testing.assert_close(actual[:, :, 0, 0], images[list(expected_indices), :, 0, 0])
    assert len(result.history) == 5
    assert [record["step"] for record in result.history] == [1, 2, 3, 4, 5]
    assert all(
        {"loss", "patch_grad_norm", "patch_min", "patch_mean", "patch_max", "elapsed_seconds"}
        <= record.keys()
        for record in result.history
    )
    assert all(record["patch_grad_norm"] > 0 for record in result.history)
    assert [record["elapsed_seconds"] for record in result.history] == sorted(
        record["elapsed_seconds"] for record in result.history
    )
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4
    assert all("images/s" in line and "ETA" in line for line in lines)
    assert [line.split(" | ")[0] for line in lines] == [
        "Patch step 1/5", "Patch step 2/5", "Patch step 4/5", "Patch step 5/5"
    ]


@pytest.mark.parametrize("location", [None, (0, 1)])
def test_fixed_placement_and_classifier_stays_frozen(location):
    loader, images = make_loader(count=2, batch_size=2)
    model = RecordingClassifier()
    model.train()
    original_weight = model.scale.detach().clone()
    result = train_untargeted_patch(
        model, loader, patch_size=2, device="cpu", location=location, steps=2
    )

    top, left = location if location is not None else (2, 2)
    expected = images.clone()
    expected[:, :, top : top + 2, left : left + 2] = result.random_patch
    torch.testing.assert_close(model.seen_images[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(model.scale, original_weight, rtol=0, atol=0)
    assert model.scale.grad is None
    assert model.scale.requires_grad
    assert model.training and model.seen_modes == [False, False]
    assert result.learned_patch.shape == (3, 2, 2)
    assert torch.all((0 <= result.learned_patch) & (result.learned_patch <= 1))
    assert torch.all((0 <= result.random_patch) & (result.random_patch <= 1))
    assert all(0 <= record["patch_min"] <= record["patch_mean"] <= record["patch_max"] <= 1
               for record in result.history)


def test_empty_loader_is_rejected():
    loader = DataLoader(
        TensorDataset(torch.empty(0, 3, 4, 4), torch.empty(0, dtype=torch.long)),
        batch_size=2,
    )
    with pytest.raises(ValueError, match="empty loader"):
        train_untargeted_patch(RecordingClassifier(), loader, patch_size=2, device="cpu", steps=1)


@pytest.mark.parametrize(
    "option,value",
    [("patch_size", 0), ("steps", 0), ("learning_rate", 0), ("learning_rate", float("inf")),
     ("location", (0, 1.5)), ("log_every", 0)],
)
def test_invalid_configuration_is_rejected(option, value):
    loader, _ = make_loader()
    arguments = {"patch_size": 2, "device": "cpu", "steps": 1, option: value}
    with pytest.raises(ValueError):
        train_untargeted_patch(RecordingClassifier(), loader, **arguments)
