"""The official test-batch loader, on synthetic offline fixtures."""

import hashlib
import io
import pickle
import tarfile

import numpy as np
import pytest
import torch

from datasets import official_test


def fake_batch(per_class=1000, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(10), per_class)
    data = rng.integers(0, 256, size=(labels.size, 3072), dtype=np.uint8)
    return pickle.dumps({"data": data, "labels": labels.tolist()}), data, labels


def write_extracted(root, raw):
    folder = root / "cifar-10-batches-py"
    folder.mkdir(parents=True)
    (folder / "test_batch").write_bytes(raw)


def write_archive(root, raw):
    with tarfile.open(root / "cifar-10-python.tar.gz", "w:gz") as handle:
        info = tarfile.TarInfo("cifar-10-batches-py/test_batch")
        info.size = len(raw)
        handle.addfile(info, io.BytesIO(raw))


@pytest.fixture
def accept_fake_md5(monkeypatch):
    def accept(raw):
        monkeypatch.setattr(official_test, "TEST_MD5", hashlib.md5(raw).hexdigest())
    return accept


def test_loads_extracted_batch_in_original_order(tmp_path, accept_fake_md5):
    raw, data, labels = fake_batch()
    write_extracted(tmp_path, raw)
    accept_fake_md5(raw)
    dataset = official_test.OfficialCIFAR10Test(tmp_path)
    assert len(dataset) == 10000
    image, label = dataset[1234]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    expected = torch.from_numpy(data[1234].reshape(3, 32, 32)).float() / 255
    assert torch.equal(image, expected)
    assert int(label) == labels[1234] and label.dtype == torch.int64
    assert dataset.provenance["test_batch_source"].startswith("extracted")


def test_reads_from_archive_when_not_extracted(tmp_path, accept_fake_md5, monkeypatch):
    raw, data, _ = fake_batch(seed=1)
    write_archive(tmp_path, raw)
    accept_fake_md5(raw)
    monkeypatch.setattr(official_test, "check_integrity", lambda path, md5: True)
    dataset = official_test.OfficialCIFAR10Test(tmp_path)
    assert dataset.provenance["test_batch_source"].startswith("archive")
    assert np.array_equal(dataset.images.reshape(10000, -1), data)


def test_refuses_corrupted_archive(tmp_path, monkeypatch):
    raw, _, _ = fake_batch()
    write_archive(tmp_path, raw)
    monkeypatch.setattr(official_test, "check_integrity", lambda path, md5: False)
    with pytest.raises(ValueError, match="archive failed MD5"):
        official_test.OfficialCIFAR10Test(tmp_path)


def test_refuses_batch_with_wrong_md5(tmp_path):
    raw, _, _ = fake_batch()
    write_extracted(tmp_path, raw)
    with pytest.raises(ValueError, match="MD5"):
        official_test.OfficialCIFAR10Test(tmp_path)


def test_refuses_unbalanced_batch(tmp_path, accept_fake_md5):
    labels = [0] * 10000
    raw = pickle.dumps({"data": np.zeros((10000, 3072), np.uint8), "labels": labels})
    write_extracted(tmp_path, raw)
    accept_fake_md5(raw)
    with pytest.raises(ValueError, match="1,000 images per class"):
        official_test.OfficialCIFAR10Test(tmp_path)


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        official_test.OfficialCIFAR10Test(tmp_path)


def test_training_adapter_still_refuses_test_split(tmp_path):
    from datasets.official_cifar10 import OfficialCIFAR10

    with pytest.raises(ValueError, match="official test is intentionally unavailable"):
        OfficialCIFAR10(tmp_path, "test")
