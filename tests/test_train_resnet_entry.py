"""Offline CPU tests for the bounded ResNet training entry point."""

from dataclasses import replace
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from evaluation.clean import ClassificationMetrics
from scripts import train_resnet as entry


class TinyOfficialSplit(Dataset):
    classes = entry.CLASS_NAMES
    provenance = {"split_file_sha256": "synthetic-split"}

    def __init__(self, split):
        count = 6 if split == "train" else 4
        values = torch.linspace(0.1, 0.9, count)
        self.images = values[:, None, None, None].expand(count, 3, 32, 32).clone()
        self.labels = torch.arange(count) % 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1))
        self.classifier = nn.Linear(3, 10)

    def forward(self, images):
        normalized = (images - self.mean) / self.std
        return self.classifier(normalized.mean(dim=(2, 3)))


@pytest.fixture
def tiny_pipeline(monkeypatch):
    monkeypatch.setattr(entry, "load_datasets", lambda _root: (
        TinyOfficialSplit("train"), TinyOfficialSplit("val")))
    monkeypatch.setattr(entry, "CIFARResNet18", TinyResNet)


def smoke_config(tmp_path, **overrides):
    config = entry.TrainConfig(
        data_root="unused", output_dir=str(tmp_path), mode="smoke", device="cpu",
        epochs=2, batch_size=2, train_batches=1, val_batches=1,
        run_epochs=1, log_every=1,
    )
    return replace(config, **overrides)


def test_cli_requires_explicit_mode_and_bounded_smoke_limits():
    base = ["--data-root", "data", "--output-dir", "results", "--device", "cpu"]
    with pytest.raises(SystemExit):
        entry.parse_args(base)
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "smoke"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "full", "--train-batches", "1"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "smoke", "--train-batches", "1",
                                 "--val-batches", "1", "--run-epochs", "0"])
    full = entry.parse_args(base + ["--mode", "full"])
    assert (full.epochs, full.batch_size, full.learning_rate, full.momentum,
            full.weight_decay, full.seed) == (100, 64, 0.05, 0.9, 0.0005, 42)
    assert full.run_epochs is None
    smoke = entry.parse_args(base + ["--mode", "smoke", "--train-batches", "1",
                                     "--val-batches", "1", "--run-epochs", "1"])
    assert (smoke.train_batches, smoke.val_batches, smoke.run_epochs) == (1, 1, 1)
    custom = entry.parse_args(base + [
        "--mode", "full", "--epochs", "20", "--batch-size", "8",
        "--learning-rate", "0.02", "--momentum", "0.8", "--weight-decay", "0.001",
        "--seed", "7", "--num-workers", "2", "--log-every", "3", "--run-epochs", "1",
    ])
    assert (custom.epochs, custom.batch_size, custom.learning_rate, custom.momentum,
            custom.weight_decay, custom.seed, custom.num_workers, custom.log_every,
            custom.run_epochs) == (20, 8, 0.02, 0.8, 0.001, 7, 2, 3, 1)


@pytest.mark.parametrize("changes", [
    {"learning_rate": float("inf")}, {"batch_size": 0}, {"num_workers": 1},
    {"train_batches": None}, {"val_batches": 0}, {"run_epochs": 3},
])
def test_invalid_smoke_config_is_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        smoke_config(tmp_path, **changes)


def test_smoke_run_is_partial_labeled_and_separate(tmp_path, tiny_pipeline, capsys):
    history = entry.run_training(smoke_config(tmp_path))
    row = history[0]
    text = capsys.readouterr().out
    assert len(history) == 1
    assert row["scope"] == "SMOKE_PARTIAL"
    assert (row["train_samples"], row["val_samples"]) == (2, 2)
    assert "SMOKE_PARTIAL" in text and "images/s=" in text and "ETA=" in text
    assert (tmp_path / "smoke" / "last.pt").is_file()
    assert (tmp_path / "smoke" / "best.pt").is_file()
    assert not (tmp_path / "full").exists()
    assert "SMOKE_PARTIAL" in (tmp_path / "smoke" / "metrics.json").read_text()


def test_checkpoint_roundtrip_restores_training_and_rng_state(tmp_path, tiny_pipeline):
    config = smoke_config(tmp_path)
    entry.run_training(config)
    path = tmp_path / "smoke" / "last.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["epoch"] == saved["best_epoch"] == 1
    assert saved["best_val_accuracy"] == saved["history"][0]["val_accuracy"]
    assert saved["dataset"]["split_sha256"] == "synthetic-split"
    assert saved["preprocessing"]["normalization"] == "inside_model"
    assert saved["environment"]["torch"] == str(torch.__version__)
    assert saved["optimizer_state"] and saved["scheduler_state"]
    expected_random = (random.random(), np.random.random(), torch.rand(1))

    model = TinyResNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                                momentum=config.momentum, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    restored = entry.load_checkpoint(path, model, optimizer, scheduler, replace(config, resume=True),
                                     saved["dataset"])
    assert restored["scheduler_state"] == scheduler.state_dict()
    assert optimizer.param_groups[0]["lr"] == saved["optimizer_state"]["param_groups"][0]["lr"]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, saved["model_state"][name], rtol=0, atol=0)
    assert random.random() == expected_random[0]
    assert np.random.random() == expected_random[1]
    torch.testing.assert_close(torch.rand(1), expected_random[2], rtol=0, atol=0)
    with pytest.raises(ValueError, match="configuration"):
        entry.load_checkpoint(path, model, optimizer, scheduler,
                              replace(config, learning_rate=0.1), saved["dataset"])
    with pytest.raises(ValueError, match="dataset"):
        entry.load_checkpoint(path, model, optimizer, scheduler, config,
                              {**saved["dataset"], "split_sha256": "different"})


def test_resume_matches_uninterrupted_schedule_and_weights(tmp_path, tiny_pipeline):
    full_config = smoke_config(tmp_path / "uninterrupted", run_epochs=2)
    full_history = entry.run_training(full_config)
    split_config = smoke_config(tmp_path / "resumed", run_epochs=1)
    first = entry.run_training(split_config)
    resumed_history = entry.run_training(replace(split_config, resume=True))

    assert len(first) == 1 and len(full_history) == len(resumed_history) == 2
    for left, right in zip(full_history, resumed_history):
        for key in ("lr", "next_lr", "train_loss", "train_accuracy", "val_loss", "val_accuracy"):
            assert left[key] == pytest.approx(right[key])
    complete = torch.load(tmp_path / "uninterrupted" / "smoke" / "last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed" / "smoke" / "last.pt", weights_only=True)
    assert complete["scheduler_state"] == resumed["scheduler_state"]
    for key in complete["model_state"]:
        torch.testing.assert_close(complete["model_state"][key], resumed["model_state"][key],
                                   rtol=0, atol=0)


@pytest.mark.parametrize("scores", [(0.8, 0.2), (0.8, 0.8)])
def test_best_checkpoint_keeps_first_best_epoch(tmp_path, tiny_pipeline, monkeypatch, scores):
    iterator = iter(scores)
    monkeypatch.setattr(entry, "evaluate_clean", lambda *_args: ClassificationMetrics(1.0, next(iterator), 2))
    entry.run_training(smoke_config(tmp_path, run_epochs=2))

    best = torch.load(tmp_path / "smoke" / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "smoke" / "last.pt", weights_only=True)
    assert best["epoch"] == best["best_epoch"] == 1
    assert last["epoch"] == 2 and last["best_epoch"] == 1
    assert last["best_val_accuracy"] == 0.8


def test_output_overwrite_and_missing_resume_are_rejected(tmp_path, tiny_pipeline):
    config = smoke_config(tmp_path)
    entry.run_training(config)
    with pytest.raises(FileExistsError, match="already exists"):
        entry.run_training(config)
    with pytest.raises(FileNotFoundError, match="Cannot resume"):
        entry.run_training(replace(config, output_dir=str(tmp_path / "missing"), resume=True))


def test_smoke_limits_must_exclude_part_of_both_splits(tmp_path, tiny_pipeline):
    with pytest.raises(ValueError, match="smaller than"):
        entry.run_training(smoke_config(tmp_path, train_batches=3))
    assert not (tmp_path / "smoke").exists()
