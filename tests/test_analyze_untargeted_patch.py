"""Synthetic-artifact tests for saved validation patch analysis."""

import csv
import json

import pytest
import torch

from scripts import analyze_untargeted_patch as analysis


SUCCESSES = {3: (19, 15), 5: (75, 26), 7: (224, 48), 16: (4281, 957)}


def write_run(directory, size):
    directory.mkdir(parents=True)
    learned_count, random_count = SUCCESSES[size]
    random = torch.rand(3, size, size, generator=torch.Generator().manual_seed(42))
    learned = (random + 0.1).clamp(0, 1)
    torch.save({
        "learned_patch": learned,
        "random_patch": random,
        "location": (32 - size, 32 - size),
        "patch_size": size,
        "checkpoint_sha256": "checkpoint-hash",
    }, directory / "patch.pt")
    with (directory / "optimization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "step", "loss", "patch_grad_norm", "patch_min", "patch_mean", "patch_max", "elapsed_seconds"
        ))
        writer.writeheader()
        writer.writerows({
            "step": step, "loss": 1 / step, "patch_grad_norm": 0.1,
            "patch_min": 0.1, "patch_mean": 0.5, "patch_max": 0.9,
            "elapsed_seconds": step / 10,
        } for step in range(1, 501))
    (directory / "evaluation.json").write_text(json.dumps({
        "total_samples": 5000,
        "clean_correct": 4768,
        "learned_successes": learned_count,
        "random_successes": random_count,
        "learned_asr": learned_count / 4768,
        "random_asr": random_count / 4768,
        "clean_accuracy": 4768 / 5000,
        "learned_accuracy": 0.9,
        "random_accuracy": 0.9,
        "scope": "FULL_VALIDATION",
        "validation_batches": 40,
    }), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps({
        "configuration": {
            "mode": "full", "device": "cuda", "patch_size": size, "batch_size": 128,
            "steps": 500, "learning_rate": 0.05, "seed": 42, "log_every": 25,
            "eval_batches": None,
        },
        "checkpoint": {"sha256": "checkpoint-hash", "architecture": "resnet18"},
        "dataset_provenance": {
            "dataset_source": "official_cifar10", "split_seed": 42,
            "train_size": 45000, "val_size": 5000,
            "official_test_instantiated": False, "split_file_sha256": "split-hash",
        },
        "location": (32 - size, 32 - size),
        "scope": "FULL_VALIDATION",
    }), encoding="utf-8")


@pytest.fixture
def runs(tmp_path):
    directories = {size: tmp_path / f"size-{size}" for size in analysis.PATCH_SIZES}
    for size, directory in directories.items():
        write_run(directory, size)
    return directories


def test_summary_uses_exact_recorded_counts_and_pixel_coverage(runs):
    _, rows = analysis.summarize_runs(runs)
    assert [row["patch_size"] for row in rows] == [3, 5, 7, 16]
    for row in rows:
        size = row["patch_size"]
        learned, random = SUCCESSES[size]
        assert row["split"] == "validation"
        assert row["patch_pixels"] == size * size
        assert row["pixel_coverage_fraction"] == pytest.approx(size * size / 1024)
        assert row["pixel_coverage_percent"] == pytest.approx(size * size / 1024 * 100)
        assert (row["total_samples"], row["clean_correct"]) == (5000, 4768)
        assert (row["learned_successes"], row["random_successes"]) == (learned, random)
        assert row["learned_asr"] == pytest.approx(learned / 4768)
        assert row["random_asr"] == pytest.approx(random / 4768)
        assert row["asr_difference_pp"] == pytest.approx((learned - random) / 4768 * 100)


@pytest.mark.parametrize("field,value", [
    ("seed", 43), ("learning_rate", 0.01), ("batch_size", 64),
])
def test_mismatched_optimizer_settings_or_seed_are_rejected(runs, field, value):
    path = runs[5] / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["configuration"][field] = value
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="not comparable"):
        analysis.summarize_runs(runs)


def test_mismatched_checkpoint_or_provenance_is_rejected(runs):
    path = runs[7] / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["dataset_provenance"]["split_file_sha256"] = "different"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="not comparable"):
        analysis.summarize_runs(runs)


def test_mismatched_checkpoint_identity_is_rejected(runs):
    path = runs[5] / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["checkpoint"]["epoch"] = 98
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="not comparable"):
        analysis.summarize_runs(runs)


def test_invalid_count_or_partial_scope_is_rejected(runs):
    path = runs[16] / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    evaluation["learned_successes"] += 1
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent validation"):
        analysis.summarize_runs(runs)
    evaluation["scope"] = "SMOKE_PARTIAL"
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    with pytest.raises(ValueError, match="full-validation"):
        analysis.summarize_runs(runs)


def test_analysis_writes_separate_summary_and_plot_files(runs, tmp_path, capsys):
    output = tmp_path / "analysis"
    analysis.analyze(runs, output)
    names = {path.name for path in output.iterdir()}
    expected = {"validation_summary.csv"}
    for stem in (
        "validation_asr_learned_vs_random", "validation_asr_improvement",
        "optimization_loss_curves", "validation_patch_gallery",
    ):
        expected.update((stem + ".pdf", stem + ".png"))
    assert names == expected
    with (output / "validation_summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert all(row["split"] == "validation" for row in rows)
    assert float(rows[-1]["asr_difference_pp"]) == pytest.approx(69.71476510067114)
    assert all(set(path.name for path in directory.iterdir()) == set(analysis.ARTIFACT_NAMES)
               for directory in runs.values())
    assert "Per-image prediction data: unavailable" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        analysis.analyze(runs, output)
