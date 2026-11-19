"""CPU checks for the ResNet targeted final-test evaluation entry point."""

import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import evaluate_resnet_targeted_final as final


def arguments(tmp_path, *extra):
    return ["--split", "val", "--data-root", str(tmp_path / "data"),
            "--checkpoint", str(tmp_path / "best.pt"), "--output-dir",
            str(tmp_path / "new-results"), "--device", "cpu", *extra]


def test_cli_requires_validation_for_test_and_refuses_existing_outputs(tmp_path):
    assert final.parse_args(arguments(tmp_path)).split == "val"
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path, "--validation-report", "report.json"))
    test_args = arguments(tmp_path)
    test_args[1] = "test"
    with pytest.raises(SystemExit):
        final.parse_args(test_args)
    assert final.parse_args([*test_args, "--validation-report", "report.json"]).split == "test"
    (tmp_path / "new-results").mkdir()
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path))


@pytest.mark.parametrize("extra", [["--batch-size", "0"], ["--num-workers", "-1"]])
def test_cli_rejects_invalid_loader_settings(tmp_path, extra):
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path, *extra))


def make_entries(seed):
    entries = []
    for size in final.SIZES:
        for target in final.TARGETS:
            location = [32 - size, 32 - size]
            entry = {"size": size, "patch_size": size, "target_class": target,
                     "location": location, "sha256": f"patch-{seed}-{size}-{target}",
                     "eligible_count": 3, "learned_successes": 2,
                     "random_successes": 1}
            payload = {"patch_size": size, "target_class": target,
                       "location": location, "checkpoint_sha256": "checkpoint",
                       "learned_patch": torch.ones(3, size, size),
                       "random_patch": torch.zeros(3, size, size)}
            entries.append((entry, payload))
    return entries


def test_all_three_manifests_and_120_patches_are_checked(monkeypatch, tmp_path):
    def loader(directory):
        seed = 42 if directory.name == "resnet-targeted" else int(directory.name[-2:])
        manifest = {
            "source_checkpoint_sha256": "checkpoint",
            "data": {"train_count": 45000, "validation_count": 5000,
                     "provenance": {"archive_sha256": "archive",
                                    "split_file_sha256": "split"}},
            "optimization": {"optimizer": "Adam", "learning_rate": 0.05,
                             "steps": 500, "batch_size": 128, "seed": seed},
        }
        return manifest, make_entries(seed)

    monkeypatch.setattr(final, "load_targeted_artifacts", loader)
    monkeypatch.setattr(final, "sha256", lambda path: "manifest-hash")
    provenance = {"archive_sha256": "archive", "split_file_sha256": "split"}
    patches, hashes = final.load_patch_sets(tmp_path, "checkpoint", provenance)
    assert len(final.validation_reference(patches)) == 120
    assert set(hashes) == {"42", "43", "44"}
    with pytest.raises(ValueError, match="incompatible"):
        final.load_patch_sets(tmp_path, "wrong-checkpoint", provenance)

    def missing_case(directory):
        manifest, entries = loader(directory)
        return manifest, entries[:-1] if directory.name.endswith("44") else entries

    monkeypatch.setattr(final, "load_targeted_artifacts", missing_case)
    with pytest.raises(ValueError, match="incompatible"):
        final.load_patch_sets(tmp_path, "checkpoint", provenance)


def test_validation_gate_requires_exact_matrix_and_identity(tmp_path):
    path = tmp_path / "report.json"
    rows = [{"seed": seed, "patch_size": size, "target_class": target}
            for seed, size, target in sorted(final.EXPECTED_CASES)]
    report = {"scope": "FULL_VALIDATION_RECHECK", "validation_verified": True,
              "official_test_evaluated": False, "split_images": 5000,
              "checkpoint_sha256": "checkpoint", "artifact_manifest_sha256": {"42": "hash"},
              "dataset_archive_sha256": "archive", "results": rows}
    path.write_text(json.dumps(report), encoding="utf-8")
    final.verify_validation_gate(path, "checkpoint", {"42": "hash"}, "archive")
    report["results"][-1] = rows[0]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="does not authorize"):
        final.verify_validation_gate(path, "checkpoint", {"42": "hash"}, "archive")


class BrightPixelModel(torch.nn.Module):
    def forward(self, images):
        bright = images.amax(dim=(1, 2, 3))
        return torch.stack((1 - bright, bright), dim=1)


def test_targeted_counts_exclude_target_class_and_share_denominator(monkeypatch):
    monkeypatch.setattr(final, "SEEDS", (42,))
    images = torch.zeros(4, 3, 32, 32)
    images[2, :, 0, 0] = 1
    labels = torch.tensor([0, 0, 1, 0])
    loader = DataLoader(TensorDataset(images, labels), batch_size=3, shuffle=False)
    patch_sets = {42: [({"patch_size": 3, "target_class": 1, "sha256": "hash"},
                        {"location": (29, 29), "learned_patch": torch.ones(3, 3, 3),
                         "random_patch": torch.zeros(3, 3, 3)})]}
    reference = {(42, 3, 1): (3, 3, 0)}
    rows, clean, predictions = final.evaluate_patch_sets(
        BrightPixelModel(), loader, patch_sets, torch.device("cpu"), reference)
    assert len(clean) == 4 and len(predictions[42]) == 2
    assert rows[0]["clean_correct"] == 4
    assert rows[0]["asr_denominator"] == 3
    assert rows[0]["learned_successes"] == 3
    assert rows[0]["random_successes"] == 0
    reference[(42, 3, 1)] = (3, 2, 0)
    with pytest.raises(ValueError, match="validation counts differ"):
        final.evaluate_patch_sets(BrightPixelModel(), loader, patch_sets,
                                  torch.device("cpu"), reference)
