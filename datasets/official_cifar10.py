"""Explicit official CIFAR-10 source; never changes the course adapter defaults."""

import hashlib
import json
from pathlib import Path
import pickle
import tarfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity, download_url


CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog",
               "frog", "horse", "ship", "truck")


def sha256(path):
    # Chunked rather than hashlib.file_digest, which needs Python 3.11+.
    # Same digest, but this module also has to import on 3.10 runtimes.
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_split_hash(train, val):
    """Hash the split's CONTENT, independent of file or NumPy encoding.

    `split_file_sha256` hashes the bytes of split_seed42.npz, which is a fine
    integrity check on one machine but is NOT portable: np.savez writes a zip,
    Python's zipfile stamps members with a create-system field that differs by
    platform, and the NumPy version can change the .npy payload encoding. Two
    machines holding the identical indices therefore disagree on the file hash,
    which makes it useless for the question that actually matters across
    machines -- "did we evaluate on the same images?".

    This hashes the indices themselves in a fixed canonical encoding (sorted,
    int64, little-endian), so equality here means the same split whatever the
    file bytes say.
    """
    digest = hashlib.sha256()
    for name, array in (("train", train), ("val", val)):
        canonical = np.sort(np.asarray(array).astype("<i8", copy=False))
        digest.update(name.encode())
        digest.update(str(canonical.size).encode())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def split_content_hash(root):
    """The portable content hash of the split stored under `root`."""
    with np.load(Path(root) / "split_seed42.npz") as data:
        return canonical_split_hash(data["train"], data["val"])


def stratified_indices(labels, seed=42, validation_per_class=500):
    labels = np.asarray(labels)
    if set(labels.tolist()) != set(range(10)):
        raise ValueError("Expected all ten official numeric labels")
    rng = np.random.Generator(np.random.PCG64(seed))
    training, validation = [], []
    for target in range(10):
        rows = np.flatnonzero(labels == target)
        if len(rows) <= validation_per_class:
            raise ValueError("Not enough images for a nonempty stratified training split")
        rows = rng.permutation(rows)
        validation.extend(rows[:validation_per_class])
        training.extend(rows[validation_per_class:])
    return np.sort(training).astype(np.int64), np.sort(validation).astype(np.int64)


def verify_classes(dataset):
    if tuple(dataset.classes) != CLASS_NAMES or dataset.class_to_idx != dict(zip(CLASS_NAMES, range(10))):
        raise ValueError("Official batches.meta class ordering mismatch")


def _load_training_data(root):
    """Verify all six official training inputs before unpickling any of them.

    Use torchvision's published filenames/checksums, never its constructor:
    CIFAR10(train=True) also hashes test_batch in its integrity check.
    """
    folder = Path(root) / CIFAR10.base_folder
    required = [*CIFAR10.train_list, (CIFAR10.meta["filename"], CIFAR10.meta["md5"])]
    for filename, checksum in required:
        if not check_integrity(str(folder / filename), checksum):
            raise RuntimeError(f"Official CIFAR-10 training input missing or corrupted: {filename}")
    batches, targets = [], []
    for filename, _ in CIFAR10.train_list:
        with (folder / filename).open("rb") as handle:
            entry = pickle.load(handle, encoding="latin1")
        batches.append(entry["data"])
        targets.extend(entry["labels"])
    with (folder / CIFAR10.meta["filename"]).open("rb") as handle:
        classes = pickle.load(handle, encoding="latin1")[CIFAR10.meta["key"]]
    data = np.vstack(batches).reshape(-1, 3, 32, 32).transpose((0, 2, 3, 1))
    return SimpleNamespace(data=data, targets=targets, classes=classes,
                           class_to_idx=dict(zip(classes, range(len(classes)))),
                           base_folder=CIFAR10.base_folder, train_list=CIFAR10.train_list,
                           meta=CIFAR10.meta, filename=CIFAR10.filename,
                           url=CIFAR10.url, tgz_md5=CIFAR10.tgz_md5)


def _extract_training_files(root):
    """Verify the transport archive and extract only training batches and metadata."""
    root = Path(root)
    archive = root / CIFAR10.filename
    if not check_integrity(str(archive), CIFAR10.tgz_md5):
        raise ValueError("Official archive failed MD5; do not use it")
    names = [name for name, _ in CIFAR10.train_list] + [CIFAR10.meta["filename"]]
    with tarfile.open(archive, "r:gz") as handle:
        members = [handle.getmember(f"{CIFAR10.base_folder}/{name}") for name in names]
        if any(not member.isfile() for member in members):
            raise ValueError("Official training archive members must be regular files")
        handle.extractall(root, members=members, filter="data")


def prepare_dataset(root):
    """Download only when explicitly invoked; refuse an existing dataset root."""
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Fresh official dataset directory required; existing files are preserved")
    download_url(CIFAR10.url, str(root), filename=CIFAR10.filename, md5=CIFAR10.tgz_md5)
    _extract_training_files(root)
    return record_dataset(root)


def record_dataset(root):
    """Record a verified new download; refuse to replace existing split/provenance."""
    root = Path(root).resolve()
    if (root / "provenance.json").exists() or (root / "split_seed42.npz").exists():
        raise ValueError("Existing official split/provenance must not be overwritten")
    dataset = _load_training_data(root)
    verify_classes(dataset)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if len(labels) != 50000 or not np.array_equal(np.bincount(labels), np.full(10, 5000)):
        raise ValueError("Official training partition must contain 5000 images per class")
    train, val = stratified_indices(labels)
    np.savez(root / "split_seed42.npz", train=train, val=val)
    batch_files = [root / dataset.base_folder / name for name, _ in dataset.train_list]
    batch_files.append(root / dataset.base_folder / dataset.meta["filename"])
    provenance = {
        "dataset_source": "official_cifar10", "source_url": dataset.url,
        "archive_md5_expected": dataset.tgz_md5, "archive_sha256": sha256(root / dataset.filename),
        "class_names": list(CLASS_NAMES), "class_to_idx": dataset.class_to_idx,
        "partition_used": "official training partition only", "official_test_instantiated": False,
        "archive_note": "Official distribution includes test_batch; it is never instantiated or used for metrics.",
        "split_seed": 42, "algorithm": "NumPy PCG64; per-class permutation, first 500 validation; indices sorted",
        "train_size": len(train), "val_size": len(val),
        "train_counts": np.bincount(labels[train]).tolist(), "val_counts": np.bincount(labels[val]).tolist(),
        "split_file_sha256": sha256(root / "split_seed42.npz"),
        "source_files_sha256": {str(p.relative_to(root)): sha256(p) for p in batch_files},
        "numpy_version": np.__version__,
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def complete_partial_download(root, workers=8):
    """Resume this workflow's interrupted official archive using checked ranges.

    Caller must stop its original downloader first. Parts use exclusive creation;
    the existing prefix is appended to, never truncated, and retained on errors.
    This is a transfer recovery utility, not an alternate data source.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import urllib.request

    root = Path(root).resolve()
    archive = root / CIFAR10.filename
    if not archive.is_file() or (root/"provenance.json").exists() or (root/CIFAR10.base_folder).exists():
        raise ValueError("Expected only this new workflow's incomplete archive")
    request = urllib.request.Request(CIFAR10.url, headers={"Range":"bytes=0-0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-0/"):
            raise ValueError("Official endpoint does not support verified byte ranges")
        total = int(response.headers["Content-Range"].split("/")[1])
    offset = archive.stat().st_size
    if not 0 < offset < total:
        raise ValueError("Expected a partial archive prefix")
    parts = root/"transfer-parts"
    parts.mkdir(exist_ok=False)
    boundaries = np.linspace(offset, total, workers+1, dtype=np.int64).tolist()

    def transfer(index):
        start, stop = boundaries[index], boundaries[index+1]-1
        req = urllib.request.Request(CIFAR10.url, headers={"Range":f"bytes={start}-{stop}"})
        path = parts/f"part-{index:02d}"
        with urllib.request.urlopen(req, timeout=60) as response, path.open("xb") as target:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}":
                raise ValueError("Mismatched official range response")
            while block := response.read(1024*1024): target.write(block)
        if path.stat().st_size != stop-start+1:
            raise ValueError("Truncated official range response")
        print(f"Official range {index+1}/{workers} verified: {stop-start+1} bytes",flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done in as_completed([pool.submit(transfer,i) for i in range(workers)]): done.result()
    assert archive.stat().st_size == offset, "Original downloader must have stopped"
    with archive.open("ab") as target:
        for index in range(workers):
            with (parts/f"part-{index:02d}").open("rb") as source:
                while block := source.read(1024*1024): target.write(block)
    _extract_training_files(root)
    return record_dataset(root)


class OfficialCIFAR10(Dataset):
    """Labeled train/validation subsets of official train=True data, raw pixels."""

    def __init__(self, root, split="train"):
        if split not in ("train", "val"):
            raise ValueError("Only train/val supported; official test is intentionally unavailable")
        self.root = Path(root).resolve()
        self.provenance = json.loads((self.root / "provenance.json").read_text())
        if self.provenance["dataset_source"] != "official_cifar10":
            raise ValueError("Explicit official dataset provenance required")
        if sha256(self.root / "split_seed42.npz") != self.provenance["split_file_sha256"]:
            raise ValueError("Split indices changed")
        base = _load_training_data(self.root)
        verify_classes(base)
        labels = np.asarray(base.targets, dtype=np.int64)
        with np.load(self.root / "split_seed42.npz", allow_pickle=False) as saved:
            expected_train, expected_val = stratified_indices(labels)
            if not (np.array_equal(saved["train"], expected_train) and np.array_equal(saved["val"], expected_val)):
                raise ValueError("Split does not match deterministic stratified seed-42 protocol")
            self.indices = saved[split].copy()
        self.images = base.data[self.indices]
        self.labels = labels[self.indices]
        self.classes = CLASS_NAMES

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).contiguous().float().div_(255)
        return image, torch.tensor(int(self.labels[index]), dtype=torch.int64)
