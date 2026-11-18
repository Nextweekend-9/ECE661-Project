"""Focused checks for ResNet seed-repeat planning, validation, and export."""

from argparse import Namespace
import csv
import json
from pathlib import Path

import pytest
import torch

from scripts.run_resnet_seed_repeats import (
    configurations, export_seed, parse_args, paths, sha256, validate_untargeted,
    write_summary,
)
from scripts.run_resnet_targeted_matrix import validate_existing as validate_targeted


def args(tmp_path):
    return Namespace(seeds=[43, 44], untargeted_sizes=[7, 16],
                     targeted_sizes=[16], targets=list(range(10)),
                     results_root=str(tmp_path / "results"),
                     artifacts_root=str(tmp_path / "artifacts"),
                     data_root=str(tmp_path / "data"),
                     checkpoint=str(tmp_path / "best.pt"), execute=False)


def make_untargeted_run(args, seed=43, size=7):
    _, folder, _ = paths(args, seed, "untargeted", size, None)
    folder.mkdir(parents=True)
    checkpoint_hash = "a" * 64
    torch.save({"learned_patch": torch.ones(3, size, size),
                "random_patch": torch.zeros(3, size, size),
                "location": (32 - size, 32 - size), "patch_size": size,
                "checkpoint_sha256": checkpoint_hash}, folder / "patch.pt")
    config = {"configuration": {"mode": "full", "device": "cuda", "patch_size": size,
                                "seed": seed, "steps": 500, "batch_size": 128,
                                "learning_rate": 0.05, "eval_batches": None,
                                "data_root": args.data_root, "checkpoint": args.checkpoint},
              "scope": "FULL_VALIDATION", "location": [32 - size, 32 - size],
              "checkpoint": {"sha256": checkpoint_hash},
              "dataset_provenance": {"archive_sha256": "b" * 64,
                                     "split_file_sha256": "c" * 64}}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    evaluation = {"scope": "FULL_VALIDATION", "total_samples": 5000,
                  "clean_correct": 4768, "learned_successes": 100,
                  "random_successes": 10, "learned_asr": 100 / 4768,
                  "random_asr": 10 / 4768}
    (folder / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
    with (folder / "optimization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "loss", "patch_grad_norm"])
        writer.writeheader()
        writer.writerows({"step": step, "loss": 1.0, "patch_grad_norm": 0.5}
                         for step in range(1, 501))
    return folder, checkpoint_hash


def test_default_plan_and_seed_isolation(tmp_path):
    config = args(tmp_path)
    groups = list(configurations(config))
    assert len(groups) == 24
    assert set(seed for seed, _, _, _ in groups) == {43, 44}
    assert {size for _, attack, size, _ in groups if attack == "untargeted"} == {7, 16}
    assert {target for _, attack, _, target in groups if attack == "targeted"} == set(range(10))
    first = paths(config, 43, "targeted", 16, 0)[1]
    second = paths(config, 44, "targeted", 16, 0)[1]
    assert first != second
    assert "seed43" in str(first) and "seed44" in str(second)


@pytest.mark.parametrize("extra", [
    ["--seeds", "42"], ["--seeds", "43", "43"],
    ["--targets", "10"], ["--targets", "0", "0"],
    ["--untargeted-sizes", "7", "7"], ["--targeted-sizes", "8"],
])
def test_rejects_invalid_selection(extra):
    with pytest.raises(SystemExit):
        parse_args(extra)


def test_resume_validator_and_corruption_detection(tmp_path):
    config = args(tmp_path)
    folder, identity = make_untargeted_run(config)
    result, provenance = validate_untargeted(folder, 7, 43, identity,
                                              config.data_root, config.checkpoint)
    assert result["learned_successes"] == 100
    assert provenance["archive_sha256"] == "b" * 64
    with pytest.raises(ValueError, match="configuration mismatch"):
        validate_untargeted(folder, 7, 44, identity, config.data_root, config.checkpoint)
    result["learned_asr"] = 0.5
    (folder / "evaluation.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="ASR mismatch"):
        validate_untargeted(folder, 7, 43, identity, config.data_root, config.checkpoint)


def test_export_is_byte_identical_and_refuses_changed_existing(tmp_path):
    config = args(tmp_path)
    folder, identity = make_untargeted_run(config)
    group = (43, "untargeted", 7, None)
    export_seed(config, 43, "untargeted", [group], identity)
    dest = Path(config.artifacts_root) / "resnet-untargeted-seed43"
    assert (dest / "size-7.pt").read_bytes() == (folder / "patch.pt").read_bytes()
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["optimization"]["seed"] == 43
    assert manifest["patches"][0]["eligible_count"] == 4768
    export_seed(config, 43, "untargeted", [group], identity)
    (dest / "size-7.pt").write_bytes(b"corrupt")
    with pytest.raises(FileExistsError, match="incomplete or differs"):
        export_seed(config, 43, "untargeted", [group], identity)


def test_summary_exact_counts_and_safe_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = args(tmp_path)
    _, identity = make_untargeted_run(config)
    Path(config.artifacts_root).mkdir()
    group = (43, "untargeted", 7, None)
    write_summary(config, [group], identity)
    summary = Path(config.artifacts_root) / "resnet-seed-repeats-summary.csv"
    with summary.open(newline="", encoding="utf-8") as handle:
        row, = list(csv.DictReader(handle))
    assert row["seed"] == "43" and row["eligible_count"] == "4768"
    assert row["learned_successes"] == "100" and row["random_successes"] == "10"
    assert row["result_directory"].startswith("results/")
    original = summary.read_bytes()
    write_summary(config, [group], identity)
    assert summary.read_bytes() == original


def test_targeted_resume_validator_checks_seed(tmp_path):
    config = args(tmp_path)
    folder, identity = make_untargeted_run(config, seed=43, size=16)
    payload = torch.load(folder / "patch.pt", weights_only=True)
    payload["target_class"] = 0
    torch.save(payload, folder / "patch.pt")
    document = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    document["configuration"]["target_class"] = 0
    document["optimizer"] = "Adam"
    (folder / "config.json").write_text(json.dumps(document), encoding="utf-8")
    evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    evaluation.update(target_class=0, eligible_count=4289,
                      learned_asr=100 / 4289, random_asr=10 / 4289)
    (folder / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
    with (folder / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({"evaluation_scope": "FULL_VALIDATION",
                   "patches": [{"file": "patch.pt", "size": 16, "target_class": 0,
                                "sha256": sha256(folder / "patch.pt")}],
                   "victim": {"best_checkpoint_sha256": identity}}, handle)
    validate_targeted(folder, 16, 0, identity, config.data_root, config.checkpoint, seed=43)
    with pytest.raises(RuntimeError, match="seed mismatch"):
        validate_targeted(folder, 16, 0, identity, config.data_root, config.checkpoint, seed=44)


def test_extends_verified_manifest_and_summary_without_changing_old_patch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = args(tmp_path)
    Path(config.artifacts_root).mkdir()
    _, identity = make_untargeted_run(config, size=7)
    small = (43, "untargeted", 7, None)
    large = (43, "untargeted", 16, None)
    export_seed(config, 43, "untargeted", [small], identity)
    write_summary(config, [small], identity)
    dest = Path(config.artifacts_root) / "resnet-untargeted-seed43"
    old_patch = (dest / "size-7.pt").read_bytes()
    make_untargeted_run(config, size=16)
    export_seed(config, 43, "untargeted", [small, large], identity)
    write_summary(config, [small, large], identity)
    assert (dest / "size-7.pt").read_bytes() == old_patch
    assert len(json.loads((dest / "manifest.json").read_text())["patches"]) == 2
    with (Path(config.artifacts_root) / "resnet-seed-repeats-summary.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
