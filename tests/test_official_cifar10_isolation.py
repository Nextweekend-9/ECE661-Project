"""Real file-access regression tests; all files here are synthetic offline fixtures."""

import builtins
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torchvision.datasets import CIFAR10

from datasets import official_cifar10 as official


@contextmanager
def forbid_test_file(root):
    """Audit builtins.open, pathlib/io.open and os.open before any file I/O."""
    root = Path(root).resolve()
    observed = {"opened": set(), "blocked": []}
    active = True

    def audit(event, args):
        if not active or event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(root):
            observed["opened"].add(path.relative_to(root).as_posix())
            if path.name == "test_batch":
                observed["blocked"].append(str(path))
                raise AssertionError("Forbidden test_batch file access")

    sys.addaudithook(audit)
    try:
        yield observed
    finally:
        active = False


def md5(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


@pytest.fixture(scope="module")
def source_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("official-training-files")
    folder = root / CIFAR10.base_folder
    folder.mkdir()
    training = []
    for batch in range(5):
        row_ids = np.arange(batch * 10000, (batch + 1) * 10000)
        pixels = np.broadcast_to(np.arange(3072, dtype=np.uint16).astype(np.uint8), (10000, 3072)).copy()
        pixels[:, 0] = row_ids % 256
        pixels[:, 1024] = row_ids // 256 % 256
        pixels[:, 2048] = batch
        name = f"data_batch_{batch + 1}"
        path = folder / name
        with path.open("wb") as handle:
            pickle.dump({"data": pixels, "labels": (row_ids % 10).tolist()}, handle, protocol=4)
        training.append((name, md5(path)))
    meta = folder / "batches.meta"
    with meta.open("wb") as handle:
        pickle.dump({"label_names": list(official.CLASS_NAMES)}, handle, protocol=4)
    # This sentinel is deliberately invalid and must never be inspected by a loader.
    (folder / "test_batch").write_bytes(b"forbidden synthetic test sentinel")
    archive = root / CIFAR10.filename
    with tarfile.open(archive, "w:gz") as handle:
        for name, _ in training:
            handle.add(folder / name, arcname=f"{CIFAR10.base_folder}/{name}")
        handle.add(meta, arcname=f"{CIFAR10.base_folder}/batches.meta")
        member = tarfile.TarInfo(f"{CIFAR10.base_folder}/test_batch")
        payload = b"never extract this member"
        member.size = len(payload)
        handle.addfile(member, io.BytesIO(payload))
    # Only the project's metadata binding is replaced for synthetic MD5s.
    # The torchvision class/constructor and its global behavior are untouched.
    spec = SimpleNamespace(base_folder=CIFAR10.base_folder, train_list=training,
        meta={**CIFAR10.meta, "md5": md5(meta)}, filename=CIFAR10.filename,
        url=CIFAR10.url, tgz_md5=md5(archive))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(official, "CIFAR10", spec)
        with forbid_test_file(root) as accesses:
            provenance = official.record_dataset(root)
    return root, spec, provenance, accesses


@pytest.fixture
def offline_source(source_files, monkeypatch):
    root, spec, provenance, accesses = source_files
    monkeypatch.setattr(official, "CIFAR10", spec)
    return root, spec, provenance, accesses


@pytest.mark.parametrize("opener", ["builtins", "pathlib", "os", "sha256"])
def test_guard_rejects_actual_open_and_hash_operations(offline_source, opener):
    root, spec, _, _ = offline_source
    path = root / spec.base_folder / "test_batch"
    with forbid_test_file(root) as accesses:
        with pytest.raises(AssertionError, match="Forbidden test_batch"):
            if opener == "builtins":
                with builtins.open(path, "rb"):
                    pass
            elif opener == "pathlib":
                path.read_bytes()
            elif opener == "os":
                os.close(os.open(path, os.O_RDONLY))
            else:
                official.sha256(path)
    assert len(accesses["blocked"]) == 1


def test_record_and_both_splits_preserve_all_rows_without_test_access(offline_source):
    root, spec, provenance, record_accesses = offline_source
    original_split = (root / "split_seed42.npz").read_bytes()
    original_manifest = (root / "provenance.json").read_bytes()
    with forbid_test_file(root) as accesses:
        training = official.OfficialCIFAR10(root, "train")
        validation = official.OfficialCIFAR10(root, "val")
    assert not accesses["blocked"] and not record_accesses["blocked"]
    for name in [*[name for name, _ in spec.train_list], "batches.meta"]:
        assert f"{spec.base_folder}/{name}" in accesses["opened"]
        assert f"{spec.base_folder}/{name}" in record_accesses["opened"]
    assert (len(training), len(validation)) == (45000, 5000)
    assert not np.intersect1d(training.indices, validation.indices).size
    assert np.array_equal(np.sort(np.r_[training.indices, validation.indices]), np.arange(50000))
    expected_indices = official.stratified_indices(np.arange(50000) % 10)
    for dataset, expected, per_class in zip((training, validation), expected_indices, (4500, 500)):
        assert np.array_equal(dataset.indices, expected)
        assert np.array_equal(dataset.labels, expected % 10)
        assert np.array_equal(dataset.images[:, 0, 0, 0], expected % 256)
        assert np.array_equal(dataset.images[:, 0, 0, 1], expected // 256 % 256)
        assert np.array_equal(dataset.images[:, 0, 0, 2], expected // 10000)
        assert tuple(dataset.classes) == official.CLASS_NAMES
        assert np.array_equal(np.bincount(dataset.labels), np.full(10, per_class))
        image, label = dataset[0]
        assert image.shape == (3, 32, 32) and image.dtype == torch.float32
        assert 0 <= image.min() <= image.max() <= 1 and label.dtype == torch.int64
    assert (root / "split_seed42.npz").read_bytes() == original_split
    assert (root / "provenance.json").read_bytes() == original_manifest
    assert official.sha256(root / "split_seed42.npz") == provenance["split_file_sha256"]
    assert provenance["official_test_instantiated"] is False
    assert len(provenance["source_files_sha256"]) == 6


@pytest.mark.parametrize("filename", [f"data_batch_{i}" for i in range(1, 6)] + ["batches.meta"])
def test_each_training_input_checksum_is_enforced(offline_source, filename):
    root, spec, _, _ = offline_source
    path = root / spec.base_folder / filename
    with path.open("r+b") as handle:
        original = handle.read(1)
        handle.seek(0)
        handle.write(bytes([original[0] ^ 1]))
    try:
        with forbid_test_file(root) as accesses:
            with pytest.raises(RuntimeError, match=f"missing or corrupted: {filename}"):
                official.OfficialCIFAR10(root, "val")
        assert not accesses["blocked"]
    finally:
        with path.open("r+b") as handle:
            handle.write(original)


def test_missing_training_input_is_rejected(offline_source, tmp_path):
    with forbid_test_file(tmp_path):
        with pytest.raises(RuntimeError, match="data_batch_1"):
            official._load_training_data(tmp_path)


@pytest.mark.parametrize("entry", ["resnet_training", "resnet_attack", "vgg_official"])
def test_official_entrypoint_loaders_work_under_file_guard(offline_source, entry):
    from scripts import official_cifar10_experiment, run_untargeted_patch, train_resnet

    root, _, _, _ = offline_source
    loaders = {"resnet_training": train_resnet.load_datasets,
               "resnet_attack": run_untargeted_patch.load_official_splits,
               "vgg_official": official_cifar10_experiment.load_data}
    with forbid_test_file(root) as accesses:
        training, validation = loaders[entry](root)
    assert (len(training), len(validation)) == (45000, 5000)
    assert not accesses["blocked"]


def test_preparation_verifies_archive_and_extracts_training_only(offline_source, tmp_path, monkeypatch):
    root, spec, _, _ = offline_source
    destination = tmp_path / "new-official-data"
    calls = []

    def offline_download(url, target, *, filename, md5):
        calls.append((url, filename, md5))
        Path(target).mkdir()
        shutil.copyfile(root / spec.filename, Path(target) / filename)

    monkeypatch.setattr(official, "download_url", offline_download)
    with forbid_test_file(destination) as accesses:
        provenance = official.prepare_dataset(destination)
        training = official.OfficialCIFAR10(destination, "train")
        validation = official.OfficialCIFAR10(destination, "val")
    assert calls == [(spec.url, spec.filename, spec.tgz_md5)]
    assert not accesses["blocked"]
    assert not (destination / spec.base_folder / "test_batch").exists()
    assert (len(training), len(validation)) == (45000, 5000)
    assert provenance["archive_md5_expected"] == spec.tgz_md5
    assert len(provenance["source_files_sha256"]) == 6


def test_archive_checksum_is_enforced_before_extraction(offline_source, tmp_path):
    _, spec, _, _ = offline_source
    (tmp_path / spec.filename).write_bytes(b"corrupted archive")
    with forbid_test_file(tmp_path):
        with pytest.raises(ValueError, match="archive failed MD5"):
            official._extract_training_files(tmp_path)
    assert not (tmp_path / spec.base_folder).exists()
