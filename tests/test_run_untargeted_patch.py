"""CPU tests for the single-size ResNet untargeted patch experiment CLI."""

from dataclasses import replace
import csv
import json

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from attacks.train_untargeted import PatchTrainingResult
from datasets.official_cifar10 import CLASS_NAMES
from scripts import run_untargeted_patch as entry


PROVENANCE = {
    "dataset_source": "official_cifar10",
    "archive_sha256": "synthetic-archive",
    "split_file_sha256": "synthetic-split",
    "split_seed": 42,
}


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.2023, 0.1994, 0.2010)).view(1, 3, 1, 1))
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, images):
        values = images.mean(dim=(1, 2, 3))
        first = self.scale * values
        return torch.cat((first[:, None], -first[:, None], first[:, None] * 0 - 2), dim=1).repeat(1, 4)[:, :10]


class TinySplit(Dataset):
    classes = CLASS_NAMES
    provenance = PROVENANCE

    def __init__(self, split):
        self.split = split
        count = 6 if split == "train" else 5
        self.images = torch.arange(1, count + 1, dtype=torch.float32).view(-1, 1, 1, 1)
        self.images = self.images.expand(count, 3, 32, 32).clone() / 10
        self.labels = torch.zeros(count, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def make_checkpoint(path, **changes):
    model = TinyResNet()
    state = {
        "format_version": 1,
        "architecture": "cifar_adapted_torchvision_resnet18",
        "weight_source": "random_initialization",
        "epoch": 99,
        "best_epoch": 99,
        "best_val_accuracy": 0.9536,
        "model_state": model.state_dict(),
        "preprocessing": entry.preprocessing_metadata(model),
        "dataset": {
            "source": "official_cifar10",
            "class_names": list(CLASS_NAMES),
            "archive_sha256": PROVENANCE["archive_sha256"],
            "split_sha256": PROVENANCE["split_file_sha256"],
            "train_size": 45000,
            "val_size": 5000,
        },
        "config": {"mode": "full", "epochs": 100},
    }
    state.update(changes)
    torch.save(state, path)
    return path


@pytest.fixture
def tiny_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "CIFARResNet18", TinyResNet)
    monkeypatch.setattr(entry, "load_official_splits", lambda _root: (TinySplit("train"), TinySplit("val")))
    return make_checkpoint(tmp_path / "best.pt")


def config(tmp_path, checkpoint, **changes):
    base = entry.PatchConfig(
        data_root="synthetic-data", checkpoint=str(checkpoint), output_dir=str(tmp_path / "out"),
        mode="smoke", device="cpu", patch_size=3, batch_size=2,
        steps=2, eval_batches=1, log_every=1,
    )
    return replace(base, **changes)


def test_cli_requires_explicit_mode_size_and_bounded_smoke():
    base = ["--data-root", "data", "--checkpoint", "best.pt", "--output-dir", "out", "--device", "cpu"]
    with pytest.raises(SystemExit):
        entry.parse_args(base)
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "smoke", "--patch-size", "3"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "smoke", "--patch-size", "3", "--steps", "500", "--eval-batches", "1"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "full", "--patch-size", "4"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "full", "--patch-size", "3", "--steps", "2"])
    with pytest.raises(SystemExit):
        entry.parse_args(base + ["--mode", "full", "--patch-size", "3", "--eval-batches", "1"])
    full = entry.parse_args(base + ["--mode", "full", "--patch-size", "16"])
    assert (full.steps, full.batch_size, full.learning_rate, full.seed, full.eval_batches) == (500, 128, 0.05, 42, None)


@pytest.mark.parametrize("changes", [
    {"architecture": "vgg"},
    {"format_version": 2},
    {"weight_source": "imagenet"},
    {"epoch": 98},
    {"preprocessing": {}},
    {"dataset": {}},
    {"model_state": {}},
])
def test_checkpoint_rejects_incompatible_metadata_or_weights(tmp_path, changes):
    path = make_checkpoint(tmp_path / "bad.pt", **changes)
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        entry.load_victim_checkpoint(path, TinyResNet(), PROVENANCE)


def test_checkpoint_loads_with_weights_only_and_freezes_model(tmp_path, monkeypatch):
    path = make_checkpoint(tmp_path / "best.pt")
    real_load = torch.load
    calls = []

    def checked_load(*args, **kwargs):
        calls.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(entry.torch, "load", checked_load)
    model = TinyResNet()
    identity = entry.load_victim_checkpoint(path, model, PROVENANCE)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert identity["sha256"] == entry.sha256_file(path)
    assert identity["epoch"] == 99
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert not model.training


def test_smoke_artifacts_and_matched_initial_patch(tmp_path, tiny_pipeline, capsys):
    settings = config(tmp_path, tiny_pipeline)
    run_dir, metrics = entry.run_experiment(settings)
    assert run_dir == tmp_path / "out" / "smoke" / "size-3"
    assert {path.name for path in run_dir.iterdir()} == {
        "patch.pt", "optimization.csv", "evaluation.json", "config.json"
    }
    patch_state = torch.load(run_dir / "patch.pt", weights_only=True)
    expected_initial = torch.rand(3, 3, 3, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(patch_state["random_patch"], expected_initial, rtol=0, atol=0)
    assert patch_state["location"] == (29, 29)
    assert patch_state["checkpoint_sha256"] == entry.sha256_file(tiny_pipeline)
    with (run_dir / "optimization.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    assert len(history) == 2
    assert [int(row["step"]) for row in history] == [1, 2]
    assert {"loss", "patch_grad_norm", "patch_min", "patch_mean", "patch_max", "elapsed_seconds"} <= history[0].keys()
    saved_metrics = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert (metrics["scope"], metrics["validation_batches"], metrics["total_samples"]) == ("SMOKE_PARTIAL", 1, 2)
    assert metrics["learned_successes"] <= metrics["clean_correct"]
    assert metrics["random_successes"] <= metrics["clean_correct"]
    metadata = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert metadata["scope"] == "SMOKE_PARTIAL"
    assert metadata["dataset_provenance"] == PROVENANCE
    assert metadata["checkpoint"]["sha256"] == entry.sha256_file(tiny_pipeline)
    assert metadata["configuration"]["steps"] == 2
    assert metadata["environment"]["torch"] == str(torch.__version__)
    text = capsys.readouterr().out
    assert "Patch step 1/2" in text and "images/s" in text and "ETA" in text
    assert "elapsed" in text
    with pytest.raises(FileExistsError, match="already exists"):
        entry.run_experiment(settings)


def test_seeded_train_loader_order_and_full_validation_boundary(tmp_path, tiny_pipeline, monkeypatch):
    seen_orders = []
    seen_steps = []
    seen_eval_counts = []

    def fake_train(_model, loader, **kwargs):
        seen_steps.append(kwargs["steps"])
        seen_orders.append([
            round(float(image[0, 0, 0]) * 10)
            for images, _ in loader for image in images
        ])
        patch = torch.full((3, kwargs["patch_size"], kwargs["patch_size"]), 0.5)
        return PatchTrainingResult(patch, patch.clone(), [{"step": 1, "loss": 1.0}])

    def fake_evaluate(_model, loader, _learned, _random, **_kwargs):
        count = sum(len(labels) for _, labels in loader)
        seen_eval_counts.append(count)
        return {"total_samples": count, "clean_correct": count,
                "learned_successes": 0, "random_successes": 0,
                "learned_asr": 0.0, "random_asr": 0.0,
                "clean_accuracy": 1.0, "learned_accuracy": 1.0, "random_accuracy": 1.0}

    monkeypatch.setattr(entry, "train_untargeted_patch", fake_train)
    monkeypatch.setattr(entry, "evaluate_untargeted", fake_evaluate)
    first = config(tmp_path / "first", tiny_pipeline)
    second = config(tmp_path / "second", tiny_pipeline)
    entry.run_experiment(first)
    entry.run_experiment(second)
    full = replace(first, mode="full", steps=500, eval_batches=None)
    run_dir, metrics = entry.run_experiment(full)

    assert seen_orders[0] == seen_orders[1] == seen_orders[2]
    assert sorted(seen_orders[0]) == [1, 2, 3, 4, 5, 6]
    assert seen_steps == [2, 2, 500]
    assert seen_eval_counts == [2, 2, 5]
    assert run_dir == tmp_path / "first" / "out" / "full" / "size-3"
    assert metrics["scope"] == "FULL_VALIDATION"
    assert metrics["validation_batches"] == 3
    assert (tmp_path / "first" / "out" / "smoke" / "size-3").exists()


def test_smoke_eval_limit_must_exclude_some_validation_data(tmp_path, tiny_pipeline):
    settings = config(tmp_path, tiny_pipeline, eval_batches=3)
    with pytest.raises(ValueError, match="exclude part"):
        entry.run_experiment(settings)
    assert not (tmp_path / "out").exists()


def test_official_split_loader_rejects_overlap(monkeypatch):
    class FakeOfficial(TinySplit):
        def __len__(self):
            return 45000 if self.split == "train" else 5000

        @property
        def indices(self):
            return [0, 1] if self.split == "train" else [1, 2]

    monkeypatch.setattr(entry, "OfficialCIFAR10", lambda _root, split: FakeOfficial(split))
    with pytest.raises(ValueError, match="overlap"):
        entry.load_official_splits("unused")
