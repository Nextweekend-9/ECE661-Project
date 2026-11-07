"""Focused CPU training/evaluation/resume tests on tiny synthetic datasets."""

from dataclasses import replace
import math
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from datasets.augmentation import AugmentedDataset
from evaluation.clean import ClassificationMetrics, evaluate_clean
from models import CIFAR10Normalize
from training import vgg


class TinyClassifier(nn.Module):
    """Fast stand-in exercising the same preprocessing/checkpoint protocol."""

    def __init__(self):
        super().__init__()
        self.preprocess = CIFAR10Normalize()
        self.features = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25))
        self.classifier = nn.Linear(3, 10)

    def forward(self, images):
        return self.classifier(self.features(self.preprocess(images)))


def tiny_data():
    generator = torch.Generator().manual_seed(123)
    images = torch.rand(6, 3, 32, 32, generator=generator)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    return TensorDataset(images, labels)


def test_training_updates_weights_and_counts_all_samples():
    model = TinyClassifier()
    before = model.classifier.weight.detach().clone()
    loader = DataLoader(tiny_data(), batch_size=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    metrics = vgg.train_one_epoch(model, loader, optimizer, "cpu")
    assert metrics.num_samples == 6
    assert math.isfinite(metrics.loss) and 0 <= metrics.accuracy <= 1
    assert not torch.equal(before, model.classifier.weight)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_clean_metrics_are_sample_weighted_and_mode_is_restored():
    logits = torch.tensor([[3., 0.], [0., 2.], [2., 0.]])
    labels = torch.tensor([0, 1, 1])
    model = nn.Identity().train()
    metrics = evaluate_clean(model, DataLoader(TensorDataset(logits, labels), batch_size=2), "cpu")
    expected_loss = nn.functional.cross_entropy(logits, labels).item()
    assert metrics.loss == pytest.approx(expected_loss)
    assert metrics.accuracy == pytest.approx(2 / 3) and metrics.num_samples == 3
    assert model.training


def test_validation_does_not_update_batchnorm_parameters_or_gradients():
    model = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2)).train()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    loader = DataLoader(TensorDataset(torch.ones(3, 3), torch.zeros(3, dtype=torch.long)), batch_size=2)
    evaluate_clean(model, loader, "cpu")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters()) and model.training


def test_augmentation_is_seeded_pixel_space_only_and_validation_is_unchanged():
    base = tiny_data()
    original = base.tensors[0].clone()
    augmented = AugmentedDataset(base)
    torch.manual_seed(42)
    first, label = augmented[0]
    torch.manual_seed(42)
    second, _ = augmented[0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first.shape == (3, 32, 32) and first.dtype == torch.float32
    assert 0 <= first.min() <= first.max() <= 1
    assert not torch.equal(first, original[0]) and label.item() == 0
    torch.testing.assert_close(base.tensors[0], original, rtol=0, atol=0)
    # Validation uses the base dataset directly; every read is identical.
    torch.testing.assert_close(base[0][0], original[0], rtol=0, atol=0)
    assert augmented.transform.transforms[0].padding == 4
    assert augmented.transform.transforms[1].p == 0.5


@pytest.mark.parametrize("training", [True, False])
def test_loader_reproducible_order_without_dropping_samples(training):
    data = TensorDataset(torch.arange(6), torch.arange(6))
    config = vgg.TrainConfig("unused", "unused", device="cpu", batch_size=2)
    def order():
        return torch.cat([labels for _, labels in
                          vgg.make_loader(data, config, training=training, epoch=1)]).tolist()
    assert order() == order()
    assert sorted(order()) == list(range(6))
    if not training:
        assert order() == list(range(6))


def test_build_datasets_preserves_original_splits(monkeypatch):
    seen = []
    class Split:
        def __init__(self, root, split):
            self.split = split
            seen.append((root, split))
        def __len__(self):
            return {"train": 45000, "val": 5000}[self.split]
    monkeypatch.setattr(vgg, "CourseCIFAR10", Split)
    train, val = vgg.build_datasets("configurable-root")
    assert seen == [("configurable-root", "train"), ("configurable-root", "val")]
    assert isinstance(train, AugmentedDataset) and not isinstance(val, AugmentedDataset)
    assert len(train) == 45000 and len(val) == 5000


def test_build_datasets_rejects_changed_split_sizes(monkeypatch):
    monkeypatch.setattr(vgg, "CourseCIFAR10", lambda *args: tiny_data())
    with pytest.raises(ValueError, match="45,000"):
        vgg.build_datasets("unused")


def test_cosine_pilot_keeps_100_epoch_schedule():
    config = vgg.TrainConfig("unused", "unused", device="cpu")
    optimizer, scheduler = vgg.make_optimizer_scheduler(TinyClassifier(), config)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert optimizer.param_groups[0]["momentum"] == 0.9
    assert optimizer.param_groups[0]["weight_decay"] == 0.0005
    optimizer.step()
    scheduler.step()
    assert scheduler.T_max == 100
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * (1 + math.cos(math.pi / 100)) / 2)


def test_checkpoint_roundtrip_restores_optimizer_scheduler_rng_and_logits(tmp_path):
    vgg.seed_everything(42)
    model = TinyClassifier()
    config = vgg.TrainConfig("unused", str(tmp_path), device="cpu", batch_size=2)
    optimizer, scheduler = vgg.make_optimizer_scheduler(model, config)
    vgg.train_one_epoch(model, DataLoader(tiny_data(), batch_size=2), optimizer, "cpu")
    scheduler.step()
    model.eval()
    images = tiny_data().tensors[0][:2]
    with torch.no_grad():
        expected = model(images)
    path = tmp_path / "state.pt"
    vgg.save_checkpoint(path, model, optimizer, scheduler, config,
                        epoch=1, best_accuracy=0.5, history=[{"epoch": 1}])
    expected_random = (random.random(), np.random.random(), torch.rand(3))
    restored = TinyClassifier().eval()
    restored_optimizer, restored_scheduler = vgg.make_optimizer_scheduler(restored, config)
    state = vgg.load_checkpoint(path, restored, restored_optimizer, restored_scheduler,
                                config=config, restore_rng=True)
    assert state["epoch"] == 1 and state["architecture"] == vgg.ARCHITECTURE
    assert state["preprocessing"]["normalization"] == "inside_model"
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    for left, right in zip(optimizer.state.values(), restored_optimizer.state.values()):
        torch.testing.assert_close(left["momentum_buffer"], right["momentum_buffer"], rtol=0, atol=0)
    assert random.random() == expected_random[0] and np.random.random() == expected_random[1]
    torch.testing.assert_close(torch.rand(3), expected_random[2], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(restored(images), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="max_epochs"):
        vgg.load_checkpoint(path, restored, config=replace(config, max_epochs=2))


def test_epoch_boundary_resume_matches_uninterrupted_run_and_preserves_best(tmp_path, monkeypatch):
    monkeypatch.setattr(vgg, "VGG16BN", TinyClassifier)
    monkeypatch.setattr(vgg, "build_datasets", lambda root: (AugmentedDataset(tiny_data()), tiny_data()))
    # Force a lower second validation score to verify best.pt is not overwritten.
    scores = iter([0.8, 0.4, 0.8, 0.4])
    monkeypatch.setattr(vgg, "evaluate_clean", lambda *args: ClassificationMetrics(1.0, next(scores), 6))
    full = vgg.TrainConfig("unused", str(tmp_path / "full"), device="cpu", batch_size=2,
                           max_epochs=2, num_threads=2, log_every=0)
    resumed = replace(full, output_dir=str(tmp_path / "resumed"))
    full_history = vgg.run_training(full)
    vgg.run_training(resumed, run_epochs=1)
    resume_history = vgg.run_training(resumed, run_epochs=1, resume=tmp_path / "resumed" / "last.pt")
    for a, b in zip(full_history, resume_history):
        for key in ("epoch", "train_loss", "train_accuracy", "val_accuracy", "lr", "next_lr"):
            assert a[key] == b[key]
    a = torch.load(tmp_path / "full" / "last.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed" / "last.pt", weights_only=True)
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    assert b["epoch"] == 2 and b["scheduler_state"]["last_epoch"] == 2
    best = torch.load(tmp_path / "resumed" / "best.pt", weights_only=True)
    assert best["epoch"] == 1 and best["best_val_accuracy"] == 0.8
    assert len((tmp_path / "resumed" / "metrics.csv").read_text().splitlines()) == 3
    with pytest.raises(ValueError, match="nonempty"):
        vgg.run_training(resumed, run_epochs=1)


@pytest.mark.parametrize("phase", ["train", "validation"])
def test_nonfinite_losses_fail_explicitly(phase):
    model = nn.Linear(2, 2)
    data = TensorDataset(torch.full((2, 2), float("nan")), torch.zeros(2, dtype=torch.long))
    loader = DataLoader(data, batch_size=2)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        if phase == "train":
            vgg.train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1), "cpu")
        else:
            evaluate_clean(model, loader, "cpu")
    assert model.training


@pytest.mark.parametrize("phase", ["train", "validation"])
def test_empty_loader_is_rejected(phase):
    model = nn.Linear(2, 2)
    loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty"):
        if phase == "train":
            vgg.train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1), "cpu")
        else:
            evaluate_clean(model, loader, "cpu")
