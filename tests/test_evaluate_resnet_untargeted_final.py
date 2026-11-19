"""CPU checks for the ResNet-only final untargeted evaluation entry point."""

import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from datasets.official_cifar10 import CLASS_NAMES
from scripts import evaluate_resnet_untargeted_final as final


def arguments(tmp_path, *extra):
    return ["--split", "val", "--data-root", str(tmp_path / "data"),
            "--checkpoint", str(tmp_path / "best.pt"), "--output-dir",
            str(tmp_path / "new-results"), "--device", "cpu", *extra]


def test_cli_requires_a_validation_gate_for_test_and_refuses_existing_outputs(tmp_path):
    parsed = final.parse_args(arguments(tmp_path))
    assert parsed.split == "val" and parsed.batch_size == 256
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path, "--validation-report", "previous.json"))
    test_args = arguments(tmp_path)
    test_args[1] = "test"
    with pytest.raises(SystemExit):
        final.parse_args(test_args)
    assert final.parse_args([*test_args, "--validation-report", "previous.json"]).split == "test"
    (tmp_path / "new-results").mkdir()
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path))


@pytest.mark.parametrize("extra", [["--batch-size", "0"], ["--num-workers", "-1"]])
def test_cli_rejects_invalid_loader_settings(tmp_path, extra):
    with pytest.raises(SystemExit):
        final.parse_args(arguments(tmp_path, *extra))


def test_validation_loader_never_constructs_official_test(monkeypatch, tmp_path):
    class Validation:
        classes = CLASS_NAMES
        provenance = {"source": "official_cifar10"}

        def __len__(self):
            return 5000

    monkeypatch.setattr(final, "OfficialCIFAR10", lambda root, split: Validation())
    monkeypatch.setattr(final, "CIFAR10", lambda **kwargs: pytest.fail("test opened during val"))
    dataset, provenance = final.load_evaluation_dataset(tmp_path, "val")
    assert len(dataset) == 5000 and provenance["source"] == "official_cifar10"


def test_test_loader_uses_official_partition_without_download(monkeypatch, tmp_path):
    class Validation:
        classes = CLASS_NAMES
        provenance = {"archive_sha256": "archive"}

        def __len__(self):
            return 5000

    class TestDataset:
        classes = CLASS_NAMES

        def __len__(self):
            return 10000

    class FakeCIFAR10:
        base_folder = "cifar-10-batches-py"
        test_list = [("test_batch", "md5")]

        def __new__(cls, *, root, train, download, transform):
            assert root == str(tmp_path) and train is False and download is False
            assert transform is not None
            return TestDataset()

    monkeypatch.setattr(final, "OfficialCIFAR10", lambda root, split: Validation())
    monkeypatch.setattr(final, "CIFAR10", FakeCIFAR10)
    monkeypatch.setattr(final, "check_integrity", lambda path, md5: True)
    dataset, provenance = final.load_evaluation_dataset(tmp_path, "test")
    assert len(dataset) == 10000 and provenance["archive_sha256"] == "archive"
    monkeypatch.setattr(final, "check_integrity", lambda path, md5: False)
    with pytest.raises(ValueError, match="missing or corrupted"):
        final.load_evaluation_dataset(tmp_path, "test")


def test_validation_reference_has_exact_twelve_counts(tmp_path):
    (tmp_path / "transfer").mkdir()
    (tmp_path / "transfer" / "resnet-white-box.json").write_text(json.dumps({
        "checkpoint_sha256": "checkpoint", "split": "val", "split_images": 5000,
        "official_test_evaluated": False,
        "results": [{"patch_size": size, "clean_accuracy": {"successes": 4},
                     "learned_patch_asr": {"successes": size},
                     "random_patch_asr": {"successes": 1}} for size in final.SIZES],
    }), encoding="utf-8")
    for seed in (43, 44):
        directory = tmp_path / f"resnet-untargeted-seed{seed}"
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({
            "patches": [{"size": size, "eligible_count": 4,
                         "learned_successes": size, "random_successes": 1}
                        for size in final.SIZES],
        }), encoding="utf-8")
    reference = final.validation_reference(tmp_path, "checkpoint")
    assert len(reference) == 12 and reference[(42, 3)] == (4, 3, 1)
    assert reference[(44, 16)] == (4, 16, 1)
    with pytest.raises(ValueError, match="incompatible"):
        final.validation_reference(tmp_path, "other-checkpoint")


def test_validation_gate_checks_identity_and_scope(tmp_path):
    path = tmp_path / "report.json"
    report = {"scope": "FULL_VALIDATION_RECHECK", "validation_verified": True,
              "official_test_evaluated": False, "checkpoint_sha256": "checkpoint",
              "artifact_manifest_sha256": {"42": "hash"},
              "dataset_archive_sha256": "archive", "results": [{}] * 12}
    path.write_text(json.dumps(report), encoding="utf-8")
    final.verify_validation_gate(path, "checkpoint", {"42": "hash"}, "archive")
    with pytest.raises(ValueError, match="does not authorize"):
        final.verify_validation_gate(path, "different", {"42": "hash"}, "archive")
    report["official_test_evaluated"] = True
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="does not authorize"):
        final.verify_validation_gate(path, "checkpoint", {"42": "hash"}, "archive")


class BrightPixelModel(torch.nn.Module):
    def forward(self, images):
        bright = images.amax(dim=(1, 2, 3))
        return torch.stack((1 - bright, bright), dim=1)


def synthetic_patch_sets():
    return {
        seed: [({"size": size, "sha256": f"hash-{seed}-{size}"},
                {"location": (32 - size, 32 - size),
                 "learned_patch": torch.ones(3, size, size),
                 "random_patch": torch.zeros(3, size, size)}) for size in final.SIZES]
        for seed in final.SEEDS
    }


def test_shared_metrics_use_clean_correct_denominator_for_all_twelve():
    images = torch.zeros(4, 3, 32, 32)
    labels = torch.tensor([0, 0, 1, 0])
    loader = DataLoader(TensorDataset(images, labels), batch_size=3, shuffle=False)
    expected = {(seed, size): (3, 3, 0) for seed in final.SEEDS for size in final.SIZES}
    rows, record, predictions = final.evaluate_patch_sets(
        BrightPixelModel(), loader, synthetic_patch_sets(), torch.device("cpu"), expected)
    assert len(rows) == 12 and len(record) == 4 and len(predictions) == 3
    assert all(row["clean_correct"] == row["asr_denominator"] == 3 for row in rows)
    assert all(row["learned_successes"] == 3 and row["random_successes"] == 0
               for row in rows)
    assert all(row["learned_asr"] == 1 and row["random_asr"] == 0 for row in rows)
    expected[(44, 16)] = (3, 2, 0)
    with pytest.raises(ValueError, match="validation counts differ"):
        final.evaluate_patch_sets(BrightPixelModel(), loader, synthetic_patch_sets(),
                                  torch.device("cpu"), expected)
