"""Offline contract tests for the official CIFAR-10 dataset adapter."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datasets import official_cifar10 as official


def official_labels():
    return np.tile(np.arange(10, dtype=np.int64), 5000)


def test_stratified_split_is_balanced_disjoint_and_deterministic():
    labels = official_labels()
    train, val = official.stratified_indices(labels)

    assert (len(train), len(val)) == (45000, 5000)
    assert np.array_equal(np.bincount(labels[train]), np.full(10, 4500))
    assert np.array_equal(np.bincount(labels[val]), np.full(10, 500))
    assert np.array_equal(np.sort(np.r_[train, val]), np.arange(50000))
    assert np.array_equal(train, official.stratified_indices(labels)[0])
    assert np.array_equal(val, official.stratified_indices(labels)[1])
    assert not np.array_equal(val, official.stratified_indices(labels, seed=43)[1])


def test_stratified_split_rejects_missing_class_and_empty_training_class():
    with pytest.raises(ValueError, match="ten"):
        official.stratified_indices(np.zeros(1000, dtype=np.int64))
    with pytest.raises(ValueError, match="nonempty"):
        official.stratified_indices(np.tile(np.arange(10), 500), validation_per_class=500)


def test_class_order_and_mapping_are_verified():
    correct = SimpleNamespace(classes=list(official.CLASS_NAMES),
                              class_to_idx=dict(zip(official.CLASS_NAMES, range(10))))
    official.verify_classes(correct)
    with pytest.raises(ValueError, match="ordering"):
        official.verify_classes(SimpleNamespace(classes=correct.classes[::-1],
                                                class_to_idx=correct.class_to_idx))
    with pytest.raises(ValueError, match="ordering"):
        official.verify_classes(SimpleNamespace(classes=correct.classes,
                                                class_to_idx={name: 0 for name in correct.classes}))


@pytest.fixture
def official_fixture(tmp_path, monkeypatch):
    labels = official_labels()
    train, val = official.stratified_indices(labels)
    split_file = tmp_path / "split_seed42.npz"
    np.savez(split_file, train=train, val=val)
    provenance = {"dataset_source": "official_cifar10",
                  "split_file_sha256": official.sha256(split_file)}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    pixel = np.array([0, 128, 255], dtype=np.uint8)
    image = np.broadcast_to(pixel, (32, 32, 3))
    source_images = np.broadcast_to(image, (50000, 32, 32, 3))
    calls = []

    def fake_cifar10(*, root, train, download):
        calls.append((root, train, download))
        return SimpleNamespace(data=source_images, targets=labels,
                               classes=list(official.CLASS_NAMES),
                               class_to_idx=dict(zip(official.CLASS_NAMES, range(10))))

    monkeypatch.setattr(official, "CIFAR10", fake_cifar10)
    return tmp_path, train, val, calls


def test_adapter_provides_raw_chw_pixels_numeric_labels_and_independent_samples(official_fixture):
    root, _, val_indices, calls = official_fixture
    dataset = official.OfficialCIFAR10(root, "val")

    assert len(dataset) == 5000
    assert np.array_equal(dataset.indices, val_indices)
    assert calls == [(str(root.resolve()), True, False)]
    image, label = dataset[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32 and image.is_contiguous()
    assert torch.equal(image[:, 0, 0], torch.tensor([0, 128 / 255, 1]))
    assert image.min() == 0 and image.max() == 1
    assert label.dtype == torch.int64 and label.item() == int(official_labels()[val_indices[0]])
    image.zero_()
    assert dataset[0][0].max() == 1


def test_adapter_rejects_test_split_and_wrong_provenance(official_fixture):
    root, _, _, calls = official_fixture
    with pytest.raises(ValueError, match="train/val"):
        official.OfficialCIFAR10(root, "test")
    assert calls == []

    manifest_path = root / "provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_source"] = "course_cifar10"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="official dataset provenance"):
        official.OfficialCIFAR10(root, "val")
    assert calls == []

    manifest["dataset_source"] = "official_cifar10"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with np.load(root / "split_seed42.npz", allow_pickle=False) as saved:
        train, val = saved["train"].copy(), saved["val"].copy()
    np.savez(root / "split_seed42.npz", train=train, val=val[::-1])
    with pytest.raises(ValueError, match="Split indices changed"):
        official.OfficialCIFAR10(root, "val")
    assert calls == []

    manifest["split_file_sha256"] = official.sha256(root / "split_seed42.npz")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="deterministic stratified"):
        official.OfficialCIFAR10(root, "val")
    assert calls == [(str(root.resolve()), True, False)]


def test_record_dataset_writes_source_and_split_provenance_without_download(tmp_path, monkeypatch):
    labels = official_labels()
    source_dir = tmp_path / "cifar"
    source_dir.mkdir()
    (tmp_path / "archive.tar.gz").write_bytes(b"archive fixture")
    (source_dir / "data_batch_1").write_bytes(b"training fixture")
    (source_dir / "batches.meta").write_bytes(b"class fixture")
    calls = []

    def fake_cifar10(*, root, train, download):
        calls.append((root, train, download))
        return SimpleNamespace(targets=labels, classes=list(official.CLASS_NAMES),
                               class_to_idx=dict(zip(official.CLASS_NAMES, range(10))),
                               base_folder="cifar", train_list=[("data_batch_1", "unused")],
                               meta={"filename": "batches.meta"}, filename="archive.tar.gz",
                               url="https://example.invalid/cifar", tgz_md5="unused")

    monkeypatch.setattr(official, "CIFAR10", fake_cifar10)
    provenance = official.record_dataset(tmp_path)

    assert calls == [(str(tmp_path.resolve()), True, False)]
    assert provenance["dataset_source"] == "official_cifar10"
    assert provenance["split_seed"] == 42
    assert (provenance["train_size"], provenance["val_size"]) == (45000, 5000)
    assert provenance["train_counts"] == [4500] * 10
    assert provenance["val_counts"] == [500] * 10
    assert provenance["class_names"] == list(official.CLASS_NAMES)
    assert provenance["split_file_sha256"] == official.sha256(tmp_path / "split_seed42.npz")
    source_file = source_dir / "data_batch_1"
    source_key = str(source_file.relative_to(tmp_path))
    assert provenance["source_files_sha256"][source_key] == official.sha256(source_file)
    assert json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8")) == provenance
    with pytest.raises(ValueError, match="must not be overwritten"):
        official.record_dataset(tmp_path)


def test_prepare_refuses_nonempty_directory_without_downloading(tmp_path, monkeypatch):
    (tmp_path / "keep.txt").write_text("preserve", encoding="utf-8")

    def no_download(**kwargs):
        raise AssertionError("Download must not be invoked")

    monkeypatch.setattr(official, "CIFAR10", no_download)
    with pytest.raises(ValueError, match="existing files"):
        official.prepare_dataset(tmp_path)
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "preserve"
