"""CPU tests for one-case ResNet targeted patch experiments."""

from dataclasses import replace
import csv
import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from attacks.targeted import targeted_loss
from datasets.official_cifar10 import CLASS_NAMES
from scripts import run_resnet_targeted_patch as entry
from scripts.train_resnet import preprocessing_metadata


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
        self.scale = nn.Parameter(torch.tensor(4.0))

    def forward(self, images):
        signal = images[:, 0, -3:, -3:].mean(dim=(1, 2))
        target = self.scale * signal
        other = target * 0 - 5
        return torch.cat((target[:, None], (target * 0 + 1)[:, None],
                          other[:, None].expand(-1, 8)), dim=1)


class TinySplit(Dataset):
    classes = CLASS_NAMES
    provenance = PROVENANCE

    def __init__(self, split):
        self.labels = np.array([0, 1, 2, 0, 1, 2] if split == "train"
                               else [0, 1, 1, 2, 0], dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.zeros(3, 32, 32), torch.tensor(int(self.labels[index]))


def make_checkpoint(path, **changes):
    model = TinyResNet()
    state = {
        "format_version": 1,
        "architecture": "cifar_adapted_torchvision_resnet18",
        "weight_source": "random_initialization",
        "epoch": 99, "best_epoch": 99, "best_val_accuracy": 0.9536,
        "model_state": model.state_dict(),
        "preprocessing": preprocessing_metadata(model),
        "dataset": {
            "source": "official_cifar10", "class_names": list(CLASS_NAMES),
            "archive_sha256": PROVENANCE["archive_sha256"],
            "split_sha256": PROVENANCE["split_file_sha256"],
            "train_size": 45000, "val_size": 5000,
        },
        "config": {"mode": "full", "epochs": 100},
    }
    state.update(changes)
    torch.save(state, path)
    return path


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    models = []

    def make_model():
        model = TinyResNet()
        models.append(model)
        return model

    monkeypatch.setattr(entry, "CIFARResNet18", make_model)
    monkeypatch.setattr(entry, "load_official_splits", lambda _root: (TinySplit("train"), TinySplit("val")))
    return make_checkpoint(tmp_path / "best.pt"), models


def settings(tmp_path, checkpoint, **changes):
    base = entry.TargetedConfig(
        data_root="synthetic-data", checkpoint=str(checkpoint),
        output_dir=str(tmp_path / "out"), mode="smoke", device="cpu",
        target_class=0, patch_size=3, batch_size=2, steps=4,
        learning_rate=0.05, seed=42, log_every=2, eval_batches=1,
    )
    return replace(base, **changes)


def test_cli_validates_target_size_and_mode_limits():
    base = ["--data-root", "data", "--checkpoint", "best.pt",
            "--output-dir", "out", "--device", "cpu"]
    for extra in (
        ["--mode", "full", "--patch-size", "3"],
        ["--mode", "full", "--target-class", "10", "--patch-size", "3"],
        ["--mode", "full", "--target-class", "0", "--patch-size", "4"],
        ["--mode", "smoke", "--target-class", "0", "--patch-size", "3"],
        ["--mode", "smoke", "--target-class", "0", "--patch-size", "3",
         "--steps", "500", "--eval-batches", "1"],
        ["--mode", "full", "--target-class", "0", "--patch-size", "3",
         "--steps", "4"],
        ["--mode", "full", "--target-class", "0", "--patch-size", "3",
         "--eval-batches", "1"],
    ):
        with pytest.raises(SystemExit):
            entry.parse_args(base + extra)
    full = entry.parse_args(base + ["--mode", "full", "--target-class", "9",
                                    "--patch-size", "16"])
    assert (full.target_class, full.patch_size, full.steps, full.batch_size,
            full.learning_rate, full.seed, full.eval_batches) == (9, 16, 500, 128, 0.05, 42, None)


@pytest.mark.parametrize("change", [
    {"target_class": -1}, {"target_class": 10}, {"patch_size": 4},
    {"seed": -1}, {"learning_rate": float("nan")}, {"batch_size": 0},
])
def test_config_rejects_invalid_values(tmp_path, change):
    with pytest.raises(ValueError):
        settings(tmp_path, "best.pt", **change)


def test_non_target_training_subset_preserves_original_dataset():
    train = TinySplit("train")
    subset = entry.non_target_subset(train, target_class=0)
    assert subset.indices == [1, 2, 4, 5]
    assert [int(subset[i][1]) for i in range(len(subset))] == [1, 2, 1, 2]
    assert train.labels.tolist() == [0, 1, 2, 0, 1, 2]


def test_smoke_uses_felix_core_and_saves_han_compatible_artifact(tmp_path, pipeline, capsys):
    checkpoint, models = pipeline
    run_dir, metrics = entry.run_experiment(settings(tmp_path, checkpoint))
    assert run_dir == tmp_path / "out" / "smoke" / "target-0-size-3"
    assert {path.name for path in run_dir.iterdir()} == {
        "patch.pt", "optimization.csv", "evaluation.json", "config.json", "manifest.json"
    }
    artifact = torch.load(run_dir / "patch.pt", map_location="cpu", weights_only=True)
    assert {"learned_patch", "random_patch", "location", "patch_size",
            "target_class", "checkpoint_sha256"} <= set(artifact)
    assert (artifact["target_class"], artifact["patch_size"], artifact["location"]) == (0, 3, (29, 29))
    expected_initial = torch.rand(3, 3, 3, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(artifact["random_patch"], expected_initial, rtol=0, atol=0)
    assert not torch.equal(artifact["learned_patch"], artifact["random_patch"])
    assert all(torch.isfinite(value).all() and bool(((value >= 0) & (value <= 1)).all())
               for value in (artifact["learned_patch"], artifact["random_patch"]))

    model = models[0]
    assert model.scale.item() == 4.0
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
    assert all(not module.training for module in model.modules())
    probe = DataLoader(entry.non_target_subset(TinySplit("train"), 0), batch_size=2)
    before = targeted_loss(model, probe, artifact["random_patch"],
                           target_class=0, location=(29, 29), device="cpu")
    after = targeted_loss(model, probe, artifact["learned_patch"],
                          target_class=0, location=(29, 29), device="cpu")
    assert after < before

    with (run_dir / "optimization.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in history] == [1, 2, 3, 4]
    assert all(float(row["gradient_l2"]) > 0 for row in history)
    assert [int(row["samples_seen"]) for row in history] == [2, 4, 6, 8]
    saved_metrics = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert metrics["scope"] == "SMOKE_PARTIAL"
    assert (metrics["total_samples"], metrics["clean_correct"],
            metrics["eligible_count"]) == (2, 1, 1)
    assert (metrics["learned_successes"], metrics["random_successes"]) == (1, 1)
    assert (metrics["learned_asr"], metrics["random_asr"]) == (1.0, 1.0)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["patches"] == [{
        "file": "patch.pt", "size": 3, "target_class": 0,
        "sha256": entry.sha256_file(run_dir / "patch.pt"),
    }]
    assert manifest["evaluation_scope"] == "SMOKE_PARTIAL"
    assert manifest["placement"]["location"] == [29, 29]
    assert artifact["checkpoint_sha256"] == manifest["victim"]["best_checkpoint_sha256"]
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))[
        "non_target_training_samples"] == 4
    output = capsys.readouterr().out
    assert "step 4/4" in output and "images/s=" in output and "elapsed=" in output and "ETA=" in output


def test_checkpoint_is_strict_and_failure_does_not_create_run(tmp_path, pipeline):
    checkpoint, _models = pipeline
    make_checkpoint(checkpoint, architecture="wrong_architecture")
    with pytest.raises(ValueError, match="architecture"):
        entry.run_experiment(settings(tmp_path, checkpoint))
    assert not (tmp_path / "out").exists()


def test_output_isolation_and_no_overwrite(tmp_path, pipeline, monkeypatch):
    checkpoint, _models = pipeline
    smoke = settings(tmp_path, checkpoint)
    run_dir, _metrics = entry.run_experiment(smoke)
    digest = entry.sha256_file(run_dir / "patch.pt")
    with pytest.raises(FileExistsError):
        entry.run_experiment(smoke)
    assert entry.sha256_file(run_dir / "patch.pt") == digest

    def fast_optimize(_model, _loader, _patch, *, steps, **_kwargs):
        return [{"step": step, "targeted_loss": 0.5, "gradient_l2": 1.0,
                 "samples_seen": step * 2} for step in range(1, steps + 1)]

    monkeypatch.setattr(entry, "optimize_targeted_patch", fast_optimize)
    full = replace(smoke, mode="full", steps=500, eval_batches=None)
    full_dir, full_metrics = entry.run_experiment(full)
    assert full_dir == tmp_path / "out" / "full" / "target-0-size-3"
    assert full_metrics["scope"] == "FULL_VALIDATION"
    assert (full_metrics["total_samples"], full_metrics["clean_correct"],
            full_metrics["eligible_count"], full_metrics["validation_batches"]) == (5, 2, 2, 3)
    assert (full_metrics["learned_successes"], full_metrics["random_successes"]) == (2, 2)
    assert (run_dir / "patch.pt").exists()


def test_smoke_batch_limit_must_leave_validation_images(tmp_path, pipeline):
    checkpoint, _models = pipeline
    with pytest.raises(ValueError, match="exclude part"):
        entry.run_experiment(settings(tmp_path, checkpoint, eval_batches=3))
    assert not (tmp_path / "out").exists()
